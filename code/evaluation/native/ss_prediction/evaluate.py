#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
二级结构预测评估脚本 v2

在指定 HDF5 测试集上评估 ESM2 LoRA 模型。

用法:
    python ss_prediction/evaluate.py \
        --config ss_prediction/configs/cameo_test_esm2_3b_lora.yaml \
        --checkpoint ss_prediction/checkpoints/esm2_3b_lora/best_model.pt

    python ss_prediction/evaluate.py \
        --config ss_prediction/configs/cameo_test_esm2_3b_lora.yaml \
        --checkpoint ss_prediction/checkpoints/esm2_3b_lora/best_model.pt \
        --output ss_prediction/eval_cameo/results.json
"""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.amp import autocast
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ss_prediction.data.ss_dataset import SSDataset, ss_collate_fn
from ss_prediction.data.turn_window_export import TurnWindowExport
from ss_prediction.models.turn_multitask import compute_turn_multitask_loss, confusion_metrics, summarize_confusion_matrix, periodic_angle_error_degrees, TURN_TYPE_NAMES, CIS_BOND_COUNT, TURN_GEOMETRY_LOGIT_THRESHOLD
from ss_prediction.data.ss_mapping import (
    SS3_LABELS,
    get_label_names,
    map_ss5_to_ss3_array,
    map_ss8_to_ss3_array,
)
from ss_prediction.contact_eval_utils import (
    CONTACT_RANKING_NON_METRIC_KEYS,
    CONTACT_RANKING_SAMPLE_COUNT_KEY,
    accumulate_contact_threshold_counts,
    build_contact_targets_from_coords as build_contact_targets_from_coords_v2,
    compute_contact_loss,
    compute_contact_threshold_counts,
    compute_contact_ranking_metrics as compute_contact_ranking_metrics_v2,
    contact_metric_semantics,
    init_contact_threshold_counts,
    resolve_contact_eval_config,
    resolve_contact_loss_config,
    summarize_contact_threshold_counts,
)


class ProbeArtifactShardWriter:
    """Bound probe artifact memory by flushing fixed-size Torch shards."""

    def __init__(
        self,
        output_path: Path,
        checkpoint_path: Path,
        dataset_name: str,
        shard_size: int = 16,
    ):
        self.index_path = output_path.with_suffix(".contact_probe.index.json")
        run_tag = datetime.now().strftime("%Y%m%dT%H%M%S%f") + f"_{os.getpid()}"
        self.shard_dir = output_path.with_suffix(".contact_probe.shards") / run_tag
        self.shard_dir.mkdir(parents=True, exist_ok=False)
        self.checkpoint_path = str(checkpoint_path)
        self.dataset_name = str(dataset_name)
        self.shard_size = max(1, int(shard_size))
        self.buffer = []
        self.shards = []
        self.sample_count = 0

    def add(self, artifact: dict) -> None:
        self.buffer.append(artifact)
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        shard_path = self.shard_dir / f"part-{len(self.shards):05d}.pt"
        torch.save(
            {
                "format": "contact_probe_shard_v1",
                "checkpoint": self.checkpoint_path,
                "dataset_name": self.dataset_name,
                "artifacts": self.buffer,
            },
            shard_path,
        )
        count = len(self.buffer)
        self.shards.append({"path": str(shard_path), "samples": count})
        self.sample_count += count
        self.buffer = []

    def finalize(self) -> dict:
        self.flush()
        manifest = {
            "format": "contact_probe_sharded_v1",
            "checkpoint": self.checkpoint_path,
            "dataset_name": self.dataset_name,
            "generated_at": datetime.now().isoformat(),
            "shard_size": self.shard_size,
            "samples": self.sample_count,
            "shards": self.shards,
        }
        temp_path = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        temp_path.replace(self.index_path)
        return manifest



class SSResidueArtifactShardWriter:
    """Opt-in, bounded-memory writer for aligned SS residue predictions and labels."""

    def __init__(
        self, output_path: Path, checkpoint_path: Path, config: dict,
        dataset_name: str, data_dir: str, split_fingerprint: dict,
        label_names: list, shard_size: int = 16, score_dtype: str = "float16",
    ):
        if output_path.exists():
            raise FileExistsError(f"refusing to overwrite evaluation output: {output_path}")
        self.index_path = output_path.with_suffix(".ss_residue_predictions.index.json")
        if self.index_path.exists():
            raise FileExistsError(f"refusing to overwrite residue artifact index: {self.index_path}")
        run_tag = datetime.now().strftime("%Y%m%dT%H%M%S%f") + f"_{os.getpid()}"
        self.shard_dir = output_path.with_suffix(".ss_residue_predictions.shards") / run_tag
        self.shard_dir.mkdir(parents=True, exist_ok=False)
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.checkpoint_sha256 = self._sha256(self.checkpoint_path)
        config_bytes = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        self.config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        self.dataset_name = str(dataset_name)
        self.data_dir = str(data_dir)
        self.split_fingerprint = split_fingerprint
        self.label_names = list(label_names)
        data_cfg = config.get("data", {}) or {}
        self.label_mapping_config = {
            "num_classes": len(self.label_names),
            "ss5_mapping": data_cfg.get("ss5_mapping"),
            "ss3_source": data_cfg.get("ss3_source"),
            "ss3_mapping": data_cfg.get("ss3_mapping"),
        }
        self.shard_size = max(1, int(shard_size))
        self.score_dtype = str(score_dtype)
        self.torch_dtype = torch.float32 if self.score_dtype == "float32" else torch.float16
        self.buffer = []
        self.shards = []
        self.sample_count = 0

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def add(self, artifact: dict) -> None:
        self.buffer.append(artifact)
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        shard_path = self.shard_dir / f"part-{len(self.shards):05d}.pt"
        temp_path = shard_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "format": "ss_residue_prediction_shard_v1",
                "checkpoint": str(self.checkpoint_path),
                "checkpoint_sha256": self.checkpoint_sha256,
                "config_sha256": self.config_sha256,
                "dataset_name": self.dataset_name,
                "artifacts": self.buffer,
            },
            temp_path,
        )
        os.replace(temp_path, shard_path)
        count = len(self.buffer)
        self.shards.append({
            "path": str(shard_path),
            "samples": count,
            "size_bytes": shard_path.stat().st_size,
            "sha256": self._sha256(shard_path),
        })
        self.sample_count += count
        self.buffer = []

    def finalize(self) -> dict:
        self.flush()
        manifest = {
            "schema_version": 1,
            "format": "ss_residue_prediction_sharded_v1",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "config_sha256": self.config_sha256,
            "dataset_name": self.dataset_name,
            "data_dir": self.data_dir,
            "split_fingerprint": self.split_fingerprint,
            "label_names": self.label_names,
            "label_mapping_config": self.label_mapping_config,
            "score_dtype": self.score_dtype,
            "crf_marginal_dtype": "float32",
            "emission_probability_semantics": "softmax over raw per-position emissions; not CRF posterior",
            "viterbi_semantics": "CRF Viterbi path when configured; otherwise emission argmax",
            "samples": self.sample_count,
            "shards": self.shards,
        }
        temp_path = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            os.link(temp_path, self.index_path)
        finally:
            temp_path.unlink(missing_ok=True)
        return manifest


@torch.no_grad()
def crf_sequence_marginals(crf, emissions: torch.Tensor) -> torch.Tensor:
    """Exact forward-backward marginals for one unpadded [length, classes] sequence."""
    if emissions.ndim != 2 or emissions.shape[0] < 1:
        raise ValueError("emissions must be a non-empty [length, classes] tensor")
    required = ("transitions", "start_transitions", "end_transitions")
    if any(not hasattr(crf, name) for name in required):
        raise TypeError("CRF does not expose torchcrf-compatible transition parameters")
    # Long chains expose cancellation error when alpha, beta and logZ are
    # accumulated independently in float32. Use float64 for the recurrence;
    # exported marginals are later stored in float32, independently of the
    # configurable emission artifact dtype.
    values = emissions.to(torch.float64)
    transitions = crf.transitions.to(torch.float64)
    start = crf.start_transitions.to(torch.float64)
    end = crf.end_transitions.to(torch.float64)
    length, classes = values.shape
    if transitions.shape != (classes, classes) or start.numel() != classes or end.numel() != classes:
        raise ValueError("CRF parameter shape does not match emission classes")
    forward = [start + values[0]]
    for t in range(1, length):
        forward.append(values[t] + torch.logsumexp(forward[-1][:, None] + transitions, dim=0))
    log_z = torch.logsumexp(forward[-1] + end, dim=0)
    backward = [None] * length
    backward[-1] = end
    for t in range(length - 2, -1, -1):
        backward[t] = torch.logsumexp(
            transitions + values[t + 1][None, :] + backward[t + 1][None, :], dim=1
        )
    marginals = torch.stack(
        [torch.exp(forward[t] + backward[t] - log_z) for t in range(length)], dim=0
    ).clamp_(0.0, 1.0)
    # Enforce the defining per-position normalization against finite-precision
    # residue error before casting to the stable float32 artifact dtype.
    row_sums = marginals.sum(dim=-1, keepdim=True)
    if not torch.isfinite(row_sums).all() or (row_sums <= 0).any():
        raise FloatingPointError("invalid CRF marginal normalization")
    return (marginals / row_sums).to(torch.float32)


def resolve_project_path(path_value: str | Path | None) -> str:
    if path_value is None:
        return ""
    path = Path(os.path.expanduser(os.path.expandvars(str(path_value))))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_filtered_state_dict(model: nn.Module, state_dict: dict):
    current = model.state_dict()
    filtered = {k: v for k, v in state_dict.items() if k in current and current[k].shape == v.shape}
    current.update(filtered)
    model.load_state_dict(current, strict=False)


def resolve_length_bins(config: dict):
    ec = config.get("evaluation", {}) or {}
    bins = ec.get("length_bins", None)
    if bins is None:
        return [(0, 128), (129, 256), (257, 512), (513, 10**9)]
    parsed = []
    for item in bins:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            parsed.append((int(item[0]), int(item[1])))
    return parsed or [(0, 128), (129, 256), (257, 512), (513, 10**9)]


def length_bucket_name(length: int, bins):
    for lo, hi in bins:
        if lo <= length <= hi:
            if hi >= 10**9:
                return f"{lo}+"
            return f"{lo}-{hi}"
    return "unknown"


def init_group_stats(num_classes: int):
    return {
        "total": 0,
        "correct": 0,
        "class_tp": np.zeros(num_classes, dtype=np.float64),
        "class_pred": np.zeros(num_classes, dtype=np.float64),
        "class_true": np.zeros(num_classes, dtype=np.float64),
    }


def accumulate_group_stats(group: dict, true_arr: np.ndarray, pred_arr: np.ndarray, num_classes: int):
    if true_arr.size == 0:
        return
    group["total"] += int(true_arr.size)
    group["correct"] += int((true_arr == pred_arr).sum())
    for c in range(num_classes):
        true_c = (true_arr == c)
        pred_c = (pred_arr == c)
        group["class_true"][c] += true_c.sum()
        group["class_pred"][c] += pred_c.sum()
        group["class_tp"][c] += (true_c & pred_c).sum()


def summarize_group_stats(group: dict, labels: list) -> dict:
    total = float(group["total"])
    if total <= 0:
        return {}
    class_tp = group["class_tp"]
    class_pred = group["class_pred"]
    class_true = group["class_true"]
    class_metrics = {}
    valid_precisions = []
    valid_recalls = []
    for idx, label in enumerate(labels):
        tp = class_tp[idx]
        pred_c = class_pred[idx]
        true_c = class_true[idx]
        fp = pred_c - tp
        fn = true_c - tp
        tn = total - tp - fp - fn
        class_accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / pred_c if pred_c > 0 else 0.0
        recall = tp / true_c if true_c > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        class_metrics[label] = {
            "accuracy": float(class_accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(true_c),
        }
        if true_c > 0:
            valid_precisions.append(precision)
            valid_recalls.append(recall)
    macro_precision = float(np.mean(valid_precisions)) if valid_precisions else 0.0
    macro_recall = float(np.mean(valid_recalls)) if valid_recalls else 0.0
    macro_f1 = (
        2 * macro_precision * macro_recall / (macro_precision + macro_recall)
        if (macro_precision + macro_recall) > 0
        else 0.0
    )
    b_support = int(class_true[labels.index("B")]) if "B" in labels else 0
    i_support = int(class_true[labels.index("I")]) if "I" in labels else 0
    return {
        "support": int(total),
        "accuracy": float(group["correct"] / max(1, total)),
        "macro_f1": float(macro_f1),
        "bi_support": {"B": b_support, "I": i_support, "B_plus_I": b_support + i_support},
        "class_metrics": class_metrics,
    }


def map_labels_to_ss3_array(labels: np.ndarray, num_classes: int) -> np.ndarray:
    if num_classes == 8:
        return map_ss8_to_ss3_array(labels)
    if num_classes == 5:
        return map_ss5_to_ss3_array(labels)
    raise ValueError(f"不支持从 Q{num_classes} 映射到 Q3")


def information_index_from_confusion(confusion: np.ndarray) -> dict:
    """Mutual-information index I(Y;Yhat)/H(Y), matching external_benchmark."""
    counts = np.asarray(confusion, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return {
            "truth_entropy": None,
            "prediction_entropy": None,
            "joint_entropy": None,
            "mutual_information": None,
            "information_index": None,
        }

    def entropy(values: np.ndarray) -> float:
        p = np.asarray(values, dtype=np.float64).ravel() / total
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    truth_entropy = entropy(counts.sum(axis=1))
    prediction_entropy = entropy(counts.sum(axis=0))
    joint_entropy = entropy(counts)
    mutual_information = truth_entropy + prediction_entropy - joint_entropy
    if abs(mutual_information) < 1e-12:
        mutual_information = 0.0
    information_index = (
        min(1.0, max(0.0, mutual_information / truth_entropy))
        if truth_entropy > 0
        else None
    )
    return {
        "truth_entropy": truth_entropy,
        "prediction_entropy": prediction_entropy,
        "joint_entropy": joint_entropy,
        "mutual_information": float(mutual_information),
        "information_index": information_index,
    }


def classification_metrics_from_confusion(confusion: np.ndarray) -> dict:
    """Return multiclass accuracy, support-weighted recall, balanced accuracy and MCC."""
    counts = np.asarray(confusion, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
        raise ValueError("confusion matrix must be square")
    total = float(counts.sum())
    if total <= 0:
        return {"accuracy": None, "balanced_accuracy": None, "mcc": None, "per_class": []}
    truth = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    tp = np.diag(counts)
    recall = np.divide(tp, truth, out=np.zeros_like(tp), where=truth > 0)
    accuracy = float(tp.sum() / total)
    valid = truth > 0
    balanced_accuracy = float(recall[valid].mean()) if valid.any() else None
    numerator = float(tp.sum() * total - np.dot(truth, predicted))
    left = total * total - float(np.dot(predicted, predicted))
    right = total * total - float(np.dot(truth, truth))
    denominator = float(np.sqrt(max(0.0, left * right)))
    mcc = numerator / denominator if denominator > 0 else 0.0
    per_class = []
    for i in range(counts.shape[0]):
        fp = predicted[i] - tp[i]
        fn = truth[i] - tp[i]
        tn = total - tp[i] - fp - fn
        precision = float(tp[i] / predicted[i]) if predicted[i] > 0 else 0.0
        class_recall = float(tp[i] / truth[i]) if truth[i] > 0 else 0.0
        f1 = 2 * precision * class_recall / (precision + class_recall) if precision + class_recall > 0 else 0.0
        per_class.append({"accuracy": float((tp[i] + tn) / total), "precision": precision,
                          "recall": class_recall, "f1": float(f1), "support": int(truth[i])})
    return {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "mcc": float(mcc), "per_class": per_class}


def qseg_distortion_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid_mask: np.ndarray,
    labels: list[str],
    num_classes: int,
) -> dict:
    """Context-aware Qseg distortion score from external_benchmark's definition."""
    states = tuple(labels[:num_classes])
    contexts = ("H", "E", "C")
    context_labels = [f"{state}_{context.lower()}" for state in states for context in contexts]
    index = {label: idx for idx, label in enumerate(context_labels)}
    counts = np.zeros((len(context_labels), len(context_labels)), dtype=np.int64)

    def q3_group(state: str) -> str:
        if state in {"H", "G", "I"}:
            return "H"
        if state in {"E", "B"}:
            return "E"
        return "C"

    def contextualize(sequence: list[str]) -> list[str]:
        groups = [q3_group(state) for state in sequence]
        out = []
        for i, state in enumerate(sequence):
            context = groups[i]
            if i > 0 and groups[i - 1] != groups[i]:
                context = groups[i - 1]
            elif i + 1 < len(groups) and groups[i + 1] != groups[i]:
                context = groups[i + 1]
            out.append(f"{state}_{context.lower()}")
        return out

    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    for row_truth, row_pred, row_valid in zip(truth, prediction, valid_mask):
        start = None
        for pos, is_valid in enumerate(np.r_[row_valid, False]):
            if is_valid and start is None:
                start = pos
            elif not is_valid and start is not None:
                end = pos
                true_states = [states[int(x)] for x in row_truth[start:end]]
                pred_states = [states[int(x)] for x in row_pred[start:end]]
                for t, p in zip(contextualize(true_states), contextualize(pred_states)):
                    counts[index[t], index[p]] += 1
                start = None

    return qseg_distortion_from_counts(counts, labels, num_classes)


def qseg_distortion_from_counts(counts: np.ndarray, labels: list[str], num_classes: int) -> dict:
    """Summarize an accumulated context-state confusion matrix."""
    states = tuple(labels[:num_classes])
    contexts = ("H", "E", "C")
    context_labels = [f"{state}_{context.lower()}" for state in states for context in contexts]
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (len(context_labels), len(context_labels)):
        raise ValueError("unexpected Qseg context confusion shape")

    def q3_group(state: str) -> str:
        if state in {"H", "G", "I"}:
            return "H"
        if state in {"E", "B"}:
            return "E"
        return "C"

    total = int(counts.sum())
    distortion = np.ones_like(counts, dtype=np.float64)
    parsed = [(item.rsplit("_", 1)[0], item.rsplit("_", 1)[1].upper()) for item in context_labels]
    for i, (true_state, true_context) in enumerate(parsed):
        for j, (pred_state, pred_context) in enumerate(parsed):
            if true_state == pred_state:
                distortion[i, j] = 0.0
            elif (
                q3_group(true_state) != q3_group(pred_state)
                and true_context == q3_group(pred_state)
                and pred_context == q3_group(true_state)
            ):
                distortion[i, j] = 0.25
    expected = float((counts / total * distortion).sum()) if total else None
    return {
        "qseg": (1.0 - expected) if expected is not None else None,
        "expected_distortion": expected,
        "total_context_states": total,
        "labels": context_labels,
        "confusion_matrix": counts.tolist(),
        "distortion_matrix": distortion.tolist(),
    }


def build_contact_targets_from_coords(
    coords: torch.Tensor,
    threshold: float = 8.0,
    min_seq_sep: int = 6,
    long_range_min_seq_sep: int = 24,
    require_nonzero: bool = False,
    range_buckets: dict | None = None,
):
    bucket_cfg = range_buckets
    if bucket_cfg is None:
        bucket_cfg = {
            "short": (min_seq_sep, 11),
            "medium": (max(min_seq_sep, 12), max(max(min_seq_sep, 12), long_range_min_seq_sep - 1)),
            "long": (long_range_min_seq_sep, None),
        }
    return build_contact_targets_from_coords_v2(
        coords=coords,
        threshold=threshold,
        min_seq_sep=min_seq_sep,
        require_nonzero=require_nonzero,
        range_buckets=bucket_cfg,
    )


def average_precision_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.size == 0:
        return 0.0
    labels = labels.astype(np.float64)
    pos_total = labels.sum()
    if pos_total <= 0:
        return 0.0
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    cumsum_pos = np.cumsum(sorted_labels)
    pos_idx = np.where(sorted_labels > 0.5)[0]
    if pos_idx.size == 0:
        return 0.0
    precision_at_pos = cumsum_pos[pos_idx] / (pos_idx + 1.0)
    return float(np.mean(precision_at_pos))


def compute_contact_ranking_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    long_range_mask: torch.Tensor | None,
    lengths: torch.Tensor,
    topk_specs: list | None = None,
    range_bucket_masks: dict | None = None,
):
    bucket_masks = dict(range_bucket_masks or {})
    if "long" not in bucket_masks and long_range_mask is not None:
        bucket_masks["long"] = long_range_mask
    metrics = compute_contact_ranking_metrics_v2(
        probs=probs,
        targets=targets,
        valid_mask=valid_mask,
        lengths=lengths,
        range_bucket_masks=bucket_masks,
        topk_specs=topk_specs,
    )
    return {k: v for k, v in metrics.items() if k != "contact_eval_breakdown"}


def compute_contact_loss_from_logits(
    contact_logits: torch.Tensor | None,
    contact_targets: torch.Tensor | None,
    loss_cfg: dict | None = None,
    range_bucket_masks: dict | None = None,
):
    """Contact loss under the same parameterization train.py uses.

    ``loss_cfg`` comes from :func:`resolve_contact_loss_config`; omitting it falls
    back to plain BCE without positive reweighting, which only matches training for
    configs that set ``multi_task.loss_type: bce`` and disable the reweighting.
    """
    cfg = dict(loss_cfg or {"loss_type": "bce", "positive_class_reweight": False})
    return compute_contact_loss(
        contact_logits=contact_logits,
        contact_targets=contact_targets,
        loss_type=str(cfg.get("loss_type", "bce")),
        focal_gamma=float(cfg.get("focal_gamma", 2.0)),
        positive_class_reweight=bool(cfg.get("positive_class_reweight", False)),
        range_bucket_masks=range_bucket_masks,
        distance_bucket_loss_weights=cfg.get("distance_bucket_loss_weights", {}),
        device=None if contact_logits is None else contact_logits.device,
    )


_EVALUATION_MODEL_CACHE = {}


def load_evaluation_model(config: dict, checkpoint_path: Path, device: torch.device):
    from ss_prediction.models.ss_model import SSPredictionModel
    """Load one checkpoint once and reuse it across consecutive benchmark datasets."""
    mc = config.get("model", {}) or {}
    lc = config.get("lora", {}) or {}
    ac = config.get("attention_contact", {}) or {}
    checkpoint_path = Path(checkpoint_path).resolve()
    stat = checkpoint_path.stat()
    cache_payload = {
        "checkpoint": str(checkpoint_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "device": str(device), "model": mc, "lora": lc, "attention_contact": ac,
        "pretrained_checkpoint": config.get("pretrained_checkpoint"),
        "turn_task": config.get("turn_task", {}) or {},
    }
    if cache_payload["turn_task"].get("freeze_inactive_heads", False):
        cache_payload["training_seed"] = staged_training_seed(config)
    cache_key = json.dumps(cache_payload, sort_keys=True, default=str)
    cached = _EVALUATION_MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    model = SSPredictionModel(
        esm_model_name=mc.get("esm_model_name", "esm2_t36_3B_UR50D"),
        num_classes=mc.get("num_classes", 8), max_length=mc.get("max_length", 1024),
        dropout=mc.get("dropout", 0.1), use_lora=lc.get("enabled", True),
        use_dora=lc.get("use_dora", False), peft_method=lc.get("peft_method", "lora"),
        lora_r=lc.get("r", 8), lora_alpha=lc.get("alpha", 16),
        lora_dropout=lc.get("dropout", 0.05),
        lora_target_modules=lc.get("target_modules", ["q_proj", "v_proj"]),
        head_hidden_dim=mc.get("head_hidden_dim", None), use_crf=mc.get("use_crf", False),
        smoother_kernel_size=mc.get("smoother_kernel_size", 0),
        smoother_type=mc.get("smoother_type", "conv"),
        bi_ssm_d_model=mc.get("bi_ssm_d_model", 128), bi_ssm_d_state=mc.get("bi_ssm_d_state", 16),
        bi_ssm_d_conv=mc.get("bi_ssm_d_conv", 4), bi_ssm_expand=mc.get("bi_ssm_expand", 2),
        bi_ssm_dropout=mc.get("bi_ssm_dropout", 0.0), bi_lstm_hidden=mc.get("bi_lstm_hidden", 128),
        bi_lstm_dropout=mc.get("bi_lstm_dropout", 0.05), ss_head_type=mc.get("ss_head_type", "linear"),
        ss_head_lstm_hidden=mc.get("ss_head_lstm_hidden", 256),
        ss_head_lstm_layers=mc.get("ss_head_lstm_layers", 1),
        ss_head_use_lstm=mc.get("ss_head_use_lstm", True),
        ss_head_use_gvp=mc.get("ss_head_use_gvp", True),
        ss_head_gvp_vector_channels=mc.get("ss_head_gvp_vector_channels", 16),
        ss_head_gvp_hidden_dim=mc.get("ss_head_gvp_hidden_dim", None),
        ss_head_gvp_dropout=mc.get("ss_head_gvp_dropout", 0.05),
        ss_head_gvp_kernel_size=mc.get("ss_head_gvp_kernel_size", 5),
        ss_head_mlp_hidden_dim=mc.get("ss_head_mlp_hidden_dim", mc.get("head_hidden_dim", 512)),
        attention_contact=ac,
        turn_task=config.get("turn_task", {}) or {},
    )
    pretrained_ckpt = config.get("pretrained_checkpoint")
    if pretrained_ckpt:
        pretrained_path = Path(pretrained_ckpt)
        if not pretrained_path.is_absolute():
            pretrained_path = PROJECT_ROOT / pretrained_ckpt
        if pretrained_path.exists():
            base_ckpt = torch.load(pretrained_path, map_location=device)
            load_filtered_state_dict(model, base_ckpt.get("model_state_dict", base_ckpt))
            print(f"已加载底座权重: {pretrained_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if config.get("turn_task", {}).get("freeze_inactive_heads", False):
        saved_config = checkpoint.get("config", {})
        verify_staged_turn_checkpoint(model, state_dict, saved_config, config)
        model.turn_training_seed = staged_training_seed(saved_config)
    load_filtered_state_dict(model, state_dict)
    model = model.to(device)
    model.eval()
    _EVALUATION_MODEL_CACHE.clear()
    _EVALUATION_MODEL_CACHE[cache_key] = model
    return model


def staged_training_seed(config):
    """Use the same seed precedence as SSTrainer."""
    return int(config.get("seed", config.get("data", {}).get("seed", 42)))


def verify_staged_turn_checkpoint(model, state, saved_config, config):
    """Check stage identity and required tensors before scoring a staged TURN model."""
    if staged_training_seed(saved_config) != staged_training_seed(config):
        raise ValueError("TURN checkpoint configuration mismatch: training_seed")
    saved = saved_config.get("turn_task", {})
    current = config["turn_task"]
    for key in ("enabled", "loss_weights", "dssp8_aux_enabled", "classic_subtype_enabled", "classic_subtype_names"):
        if key not in saved or current.get(key) != saved[key]:
            raise ValueError(f"TURN checkpoint configuration mismatch: {key}")
    for key in ("model", "lora", "pretrained_checkpoint"):
        if saved_config.get(key) != config.get(key):
            raise ValueError(f"TURN checkpoint configuration mismatch: {key}")
    active = {k for k, v in current["loss_weights"].items() if v > 0}
    if active - {"dssp8_aux"}:
        active.add("encoder")
    for name, param in model.named_parameters():
        if name.startswith("turn_heads."):
            required = name.split(".")[1] in active
        else:
            required = param.requires_grad
        if required and (name not in state or state[name].shape != param.shape):
            raise ValueError(f"TURN checkpoint missing required tensor or shape: {name}")


def run_evaluation(
    config: dict,
    checkpoint_path: Path,
    output_path: Path,
    device: torch.device,
) -> dict:
    dc = config.get("data", {})
    mc = config.get("model", {})
    lc = config.get("lora", {})
    ac = config.get("attention_contact", {}) or {}
    mt = config.get("multi_task", {}) or {}
    turn_cfg = config.get("turn_task", {}) or {}
    turn_enabled = bool(turn_cfg.get("enabled", False))
    turn_loss_weight = float(turn_cfg.get("loss_weight", 1.0))
    if turn_enabled and not turn_cfg.get("sidecar_path"):
        raise ValueError("turn_task.enabled requires turn_task.sidecar_path")
    contact_enabled = bool(ac.get("enabled", False)) and bool(mt.get("contact_enabled", False))
    save_probe_artifacts = bool(ac.get("save_probe_artifacts", False)) and bool(ac.get("enabled", False))
    probe_artifact_shard_size = int(ac.get("probe_artifact_shard_size", 16))
    probe_artifact_score_dtype = str(ac.get("probe_artifact_score_dtype", "float16")).lower()
    if probe_artifact_score_dtype not in {"float16", "float32"}:
        raise ValueError("attention_contact.probe_artifact_score_dtype must be float16 or float32")
    probe_artifact_torch_dtype = torch.float32 if probe_artifact_score_dtype == "float32" else torch.float16
    evaluation_cfg = config.get("evaluation", {}) or {}
    split_name = evaluation_cfg.get("split", "test")
    if split_name not in ("val", "test") or (split_name == "val" and not dc.get("split_manifest")):
        raise ValueError("validation evaluation requires a frozen split manifest")
    save_ss_prediction_artifacts = bool(evaluation_cfg.get("save_ss_prediction_artifacts", False))
    ss_artifact_shard_size = int(evaluation_cfg.get("ss_prediction_artifact_shard_size", 16))
    ss_artifact_score_dtype = str(evaluation_cfg.get("ss_prediction_artifact_score_dtype", "float16")).lower()
    if ss_artifact_score_dtype not in {"float16", "float32"}:
        raise ValueError("evaluation.ss_prediction_artifact_score_dtype must be float16 or float32")
    ss_artifact_torch_dtype = torch.float32 if ss_artifact_score_dtype == "float32" else torch.float16
    ss_enabled = bool(mt.get("ss_enabled", True))
    if save_ss_prediction_artifacts and not ss_enabled:
        raise ValueError("SS residue artifact export requires multi_task.ss_enabled=true")
    ss_loss_weight = float(mt.get("ss_loss_weight", 1.0))
    contact_loss_weight = float(mt.get("contact_loss_weight", 1.0))
    contact_threshold = float(ac.get("contact_threshold_angstrom", 8.0))
    min_seq_sep = int(ac.get("min_seq_sep", 6))
    long_range_min_seq_sep = int(ac.get("long_range_min_seq_sep", 24))
    require_nonzero_structure = bool(ac.get("require_nonzero_structure", False))
    structure_source = str(ac.get("structure_source", "structures_padded"))
    contact_eval_cfg = resolve_contact_eval_config(config, ac)
    contact_loss_cfg = resolve_contact_loss_config(config)
    if contact_enabled:
        print(
            "Contact loss 口径: "
            f"type={contact_loss_cfg['loss_type']}, "
            f"focal_gamma={contact_loss_cfg['focal_gamma']}, "
            f"positive_class_reweight={contact_loss_cfg['positive_class_reweight']}"
        )
    seed = int(config.get("seed", dc.get("seed", 42)))
    data_dir = resolve_project_path(dc.get("data_dir", ""))
    set_global_seed(seed)

    # 测试 DataLoader
    test_ds = SSDataset(
        data_dir=data_dir,
        num_classes=mc.get("num_classes", 8),
        max_length=mc.get("max_length", 1024),
        min_length=dc.get("min_length", 30),
        split=split_name,
        val_ratio=dc.get("val_ratio", 0.0),
        test_ratio=dc.get("test_ratio", 1.0),
        seed=seed,
        ss5_mapping=dc.get("ss5_mapping", "hegtc"),
        ss3_source=dc.get("ss3_source", "q8_mapped"),
        ss3_mapping=dc.get("ss3_mapping", "canonical"),
        use_persistent_hdf5=bool(dc.get("hdf5_persistent_handles", True)),
        load_structures=contact_enabled,
        structure_source=structure_source,
        turn_sidecar_path=(resolve_project_path(turn_cfg["sidecar_path"]) if turn_enabled else None),
        dssp8_sidecar_path=(resolve_project_path(turn_cfg["dssp8_sidecar_path"]) if turn_enabled and turn_cfg.get("dssp8_aux_enabled") else None),
        classic_subtype_names=turn_cfg.get("classic_subtype_names") if turn_enabled and turn_cfg.get("classic_subtype_enabled") else None,
        allow_missing_sidecar_ids=bool(turn_cfg.get("allow_missing_sidecar_ids", False)) if turn_enabled else False,
        split_manifest=dc.get("split_manifest"),
    )
    if test_ds.test_sealed and split_name == "test":
        raise ValueError("test set is sealed for this manifest")
    if split_name == "val" and not len(test_ds):
        raise ValueError("empty validation split")
    split_fingerprint = test_ds.split_fingerprint()
    worker_seed = seed

    def _seed_worker(worker_id: int):
        s = (int(worker_seed) + int(worker_id)) % (2**32)
        np.random.seed(s)
        random.seed(s)
        torch.manual_seed(s)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    test_loader = DataLoader(
        test_ds,
        batch_size=dc.get("batch_size", 4),
        shuffle=False,
        collate_fn=ss_collate_fn,
        num_workers=dc.get("num_workers", 0),
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
        persistent_workers=bool(dc.get("num_workers", 0) > 0),
    )

    model = load_evaluation_model(config, checkpoint_path, device)

    # 评估
    num_classes = mc.get("num_classes", 8)
    use_crf = mc.get("use_crf", False)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    labels = get_label_names(num_classes)

    total_loss = 0.0
    total_turn_loss = 0.0
    turn_presence_cm = np.zeros((2,2), dtype=np.int64)
    turn_subtype_cm = np.zeros((len(TURN_TYPE_NAMES),len(TURN_TYPE_NAMES)), dtype=np.int64)
    turn_phi_psi_abs_deg_sum = 0.0
    turn_phi_psi_angle_count = 0
    turn_omega_abs_deg_sum = 0.0
    turn_omega_angle_count = 0
    turn_ca_distance_abs_a_sum = 0.0
    turn_ca_distance_sq_a_sum = 0.0
    turn_ca_distance_count = 0
    turn_hbond_cm = np.zeros((2, 2), dtype=np.int64)
    turn_cis_cm = np.zeros((CIS_BOND_COUNT, 2, 2), dtype=np.int64)
    total_correct = 0
    total_valid = 0
    # 混淆矩阵统计: class_tp[c] = 预测为c且真实为c, class_pred[c] = 预测为c的总数, class_true[c] = 真实为c的总数
    class_tp = np.zeros(num_classes)      # True Positive per class
    class_pred = np.zeros(num_classes)    # 预测为该类的总数
    class_true = np.zeros(num_classes)    # 真实为该类的总数
    ss_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    length_bins = resolve_length_bins(config)
    length_stats = {}
    for lo, hi in length_bins:
        bucket = f"{lo}+" if hi >= 10**9 else f"{lo}-{hi}"
        length_stats[bucket] = init_group_stats(num_classes)
    family_stats = {}
    class_tp_3 = np.zeros(3)
    class_pred_3 = np.zeros(3)
    class_true_3 = np.zeros(3)
    ss_confusion_3 = np.zeros((3, 3), dtype=np.int64)
    qseg_context_counts = np.zeros((num_classes * 3, num_classes * 3), dtype=np.int64)
    contact_total_loss = 0.0
    contact_valid_pairs = 0.0
    contact_pos_pairs = 0.0
    contact_correct_pairs = 0.0
    contact_true_positive_pairs = 0.0
    contact_pred_pos_pairs = 0.0
    contact_metric_batches = 0
    contact_metric_samples = 0.0
    contact_metric_sums = {}
    per_protein_metrics = []
    contact_threshold_counts = init_contact_threshold_counts(
        bucket_names=(contact_eval_cfg.get("range_buckets") or {}).keys(),
        thresholds=contact_eval_cfg.get("probability_thresholds"),
    )
    probe_writer = None
    if save_probe_artifacts:
        dataset_name = (
            ((config.get("evaluation", {}) or {}).get("dataset_name"))
            or Path(str(data_dir)).name
            or "unknown_dataset"
        )
        probe_writer = ProbeArtifactShardWriter(
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            dataset_name=dataset_name,
            shard_size=probe_artifact_shard_size,
        )
    residue_artifact_writer = None
    if save_ss_prediction_artifacts:
        dataset_name = (
            evaluation_cfg.get("dataset_name")
            or Path(str(data_dir)).name
            or "unknown_dataset"
        )
        residue_artifact_writer = SSResidueArtifactShardWriter(
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            config=config,
            dataset_name=dataset_name,
            data_dir=data_dir,
            split_fingerprint=split_fingerprint,
            label_names=labels,
            shard_size=ss_artifact_shard_size,
            score_dtype=ss_artifact_score_dtype,
        )
    use_fp16 = config.get("use_fp16", True) and torch.cuda.is_available()

    window_export = None
    if evaluation_cfg.get("save_turn_window_artifacts", False):
        if not turn_enabled or not turn_cfg.get("freeze_inactive_heads", False):
            raise ValueError("probability export requires a stage-bound TURN checkpoint")
        window_export = TurnWindowExport(output_path.with_suffix(".turn_windows"), config, test_ds, checkpoint_path, training_seed=model.turn_training_seed)
    with torch.no_grad():
        for batch in test_loader:
            sequences = batch["sequences"]
            ss_labels = batch["ss_labels"].to(device)
            mask = batch["mask"].to(device)
            lengths = batch.get("lengths")
            family_keys = batch.get("family_keys", ["unknown"] * len(sequences))
            protein_ids = batch.get("protein_ids", [f"sample_{i}" for i in range(len(sequences))])
            dataset_indices = batch.get("dataset_indices", [-1] * len(sequences))
            structure_coords = batch.get("structure_coords")
            if structure_coords is not None:
                structure_coords = structure_coords.to(device)
            batch_sample_metrics = [
                {
                    "protein_id": str(protein_ids[i]) if i < len(protein_ids) else f"sample_{i}",
                    "family_key": str(family_keys[i]) if i < len(family_keys) else "unknown",
                    "sequence_length": int(lengths[i].item()) if lengths is not None else len(sequences[i]),
                }
                for i in range(len(sequences))
            ]

            if use_fp16:
                with autocast("cuda"):
                    outputs = model(sequences)
                    ss_logits = outputs.get("ss_logits")
                    contact_logits = outputs.get("contact_logits")
                    contact_probs = outputs.get("contact_probs")
            else:
                outputs = model(sequences)
                ss_logits = outputs.get("ss_logits")
                contact_logits = outputs.get("contact_logits")
                contact_probs = outputs.get("contact_probs")

            if window_export is not None:
                window_export.add(batch, outputs)

            min_len = min(ss_logits.shape[1], ss_labels.shape[1]) if ss_logits is not None else ss_labels.shape[1]
            ss_logits = ss_logits[:, :min_len, :] if ss_logits is not None else None
            ss_labels_trunc = ss_labels[:, :min_len]
            mask_trunc = mask[:, :min_len]

            if ss_enabled and ss_logits is not None:
                if use_crf:
                    # CRF decoding follows sequence positions, independent of whether
                    # an individual residue has an external DSSP label.  torchcrf
                    # requires the first mask position to be true and cannot represent
                    # internal label gaps, so use CE only for the auxiliary evaluation
                    # loss when a batch contains missing labels. Metrics still use CRF
                    # predictions and ignore labels < 0 below.
                    sequence_lengths = torch.as_tensor(
                        [min(len(sequence), min_len) for sequence in sequences],
                        dtype=torch.long,
                        device=device,
                    )
                    sequence_mask = (
                        torch.arange(min_len, device=device).unsqueeze(0)
                        < sequence_lengths.unsqueeze(1)
                    )
                    has_missing_labels = bool(
                        torch.any(sequence_mask & (ss_labels_trunc < 0)).item()
                    )
                    if has_missing_labels:
                        ss_loss = criterion(
                            ss_logits.reshape(-1, ss_logits.shape[-1]),
                            ss_labels_trunc.reshape(-1),
                        )
                    else:
                        ss_loss = -model.crf(
                            ss_logits,
                            ss_labels_trunc.clamp(min=0),
                            mask=sequence_mask,
                            reduction="token_mean",
                        )
                    decoded = model.crf.decode(ss_logits, mask=sequence_mask)
                    pred_classes = ss_labels_trunc.clone()
                    for i, seq_pred in enumerate(decoded):
                        pred_classes[i, :len(seq_pred)] = torch.tensor(
                            seq_pred, dtype=torch.long, device=device
                        )
                else:
                    ss_loss = criterion(
                        ss_logits.reshape(-1, ss_logits.shape[-1]),
                        ss_labels_trunc.reshape(-1),
                    )
                    pred_classes = ss_logits.argmax(dim=-1)
            else:
                ss_loss = ss_labels_trunc.sum() * 0.0

            if residue_artifact_writer is not None and ss_logits is not None:
                for i, seq in enumerate(sequences):
                    seq_len = min(len(seq), min_len)
                    seq_mask_i = mask_trunc[i, :seq_len].detach().bool()
                    truth_i = ss_labels_trunc[i, :seq_len]
                    label_mask_i = seq_mask_i & (truth_i >= 0)
                    emission_i = ss_logits[i, :seq_len].detach().float()
                    artifact = {
                        "dataset_index": int(dataset_indices[i]) if i < len(dataset_indices) else -1,
                        "protein_id": str(protein_ids[i]) if i < len(protein_ids) else f"sample_{i}",
                        "family_key": str(family_keys[i]) if i < len(family_keys) else "unknown",
                        "sequence": str(seq[:seq_len]),
                        "sequence_length": seq_len,
                        "position_indexing": "zero_based_sequence_residue_index",
                        "ss_truth_labels": truth_i.detach().cpu().to(torch.int16),
                        "sequence_mask": seq_mask_i.detach().cpu(),
                        "ss_label_mask": label_mask_i.detach().cpu(),
                        "ss_emissions": emission_i.cpu().to(ss_artifact_torch_dtype),
                        "ss_emission_softmax": torch.softmax(emission_i, dim=-1).cpu().to(ss_artifact_torch_dtype),
                        "ss_decoded_labels": pred_classes[i, :seq_len].detach().cpu().to(torch.int16),
                    }
                    if use_crf:
                        artifact["ss_crf_marginals"] = crf_sequence_marginals(
                            model.crf, emission_i
                        ).cpu().to(torch.float32)
                    residue_artifact_writer.add(artifact)

            c_targets = None
            c_valid = None
            c_long = None
            if contact_enabled and contact_logits is not None and structure_coords is not None:
                contact_len = min(contact_logits.shape[1], structure_coords.shape[1])
                c_logits = torch.nan_to_num(
                    contact_logits[:, :contact_len, :contact_len],
                    nan=0.0,
                    posinf=20.0,
                    neginf=-20.0,
                )
                c_targets, c_valid, c_bucket_masks = build_contact_targets_from_coords(
                    structure_coords[:, :contact_len, :],
                    threshold=contact_threshold,
                    min_seq_sep=min_seq_sep,
                    long_range_min_seq_sep=long_range_min_seq_sep,
                    require_nonzero=require_nonzero_structure,
                    range_buckets=contact_eval_cfg.get("range_buckets"),
                )
                if c_targets is not None:
                    contact_loss, contact_logs = compute_contact_loss_from_logits(
                        c_logits, c_targets, loss_cfg=contact_loss_cfg, range_bucket_masks=c_bucket_masks
                    )
                    if contact_logs.get("contact_valid_pairs", 0.0) > 0:
                        probs = (
                            contact_probs[:, :contact_len, :contact_len]
                            if contact_probs is not None
                            else torch.sigmoid(c_logits)
                        )
                        probs = torch.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                        valid_ct = (c_targets >= 0.0) & torch.isfinite(c_targets) & torch.isfinite(c_logits)
                        pred_bin = probs >= 0.5
                        true_bin = c_targets > 0.5
                        contact_correct_pairs += ((pred_bin == true_bin) & valid_ct).sum().item()
                        contact_true_positive_pairs += (pred_bin & true_bin & valid_ct).sum().item()
                        contact_pred_pos_pairs += (pred_bin & valid_ct).sum().item()
                        contact_valid_pairs += float(contact_logs.get("contact_valid_pairs", 0.0))
                        contact_pos_pairs += float(contact_logs.get("contact_pos_pairs", 0.0))

                        rank_metrics = compute_contact_ranking_metrics(
                            probs=probs,
                            targets=c_targets,
                            valid_mask=c_valid,
                            long_range_mask=(c_bucket_masks or {}).get("long"),
                            lengths=lengths,
                            topk_specs=contact_eval_cfg.get("topk_specs"),
                            range_bucket_masks=c_bucket_masks,
                        )
                        # 与 train.py 同一口径: 按蛋白数加权累加 -> 严格 per-protein 平均。
                        batch_samples = float(
                            rank_metrics.get(CONTACT_RANKING_SAMPLE_COUNT_KEY, 0.0)
                        )
                        for metric_key, metric_value in rank_metrics.items():
                            if metric_key in CONTACT_RANKING_NON_METRIC_KEYS:
                                continue
                            if isinstance(metric_value, (int, float)):
                                contact_metric_sums[metric_key] = (
                                    contact_metric_sums.get(metric_key, 0.0)
                                    + float(metric_value) * batch_samples
                                )
                        contact_metric_samples += batch_samples
                        contact_metric_batches += 1
                        for i in range(len(batch_sample_metrics)):
                            sample_rank_metrics = compute_contact_ranking_metrics(
                                probs=probs[i:i + 1],
                                targets=c_targets[i:i + 1],
                                valid_mask=c_valid[i:i + 1],
                                long_range_mask=(c_bucket_masks or {}).get("long", None)[i:i + 1]
                                if (c_bucket_masks or {}).get("long") is not None else None,
                                lengths=lengths[i:i + 1] if lengths is not None else None,
                                topk_specs=contact_eval_cfg.get("topk_specs"),
                                range_bucket_masks={
                                    key: value[i:i + 1] for key, value in (c_bucket_masks or {}).items()
                                },
                            )
                            batch_sample_metrics[i].update({
                                key: float(value)
                                for key, value in sample_rank_metrics.items()
                                if key not in CONTACT_RANKING_NON_METRIC_KEYS and isinstance(value, (int, float))
                            })
                        batch_threshold_counts = compute_contact_threshold_counts(
                            probs=probs,
                            targets=c_targets,
                            valid_mask=c_valid,
                            range_bucket_masks=c_bucket_masks,
                            thresholds=contact_eval_cfg.get("probability_thresholds"),
                        )
                        contact_threshold_counts = accumulate_contact_threshold_counts(
                            contact_threshold_counts,
                            batch_threshold_counts,
                        )
                    else:
                        contact_loss = ss_labels_trunc.sum() * 0.0
                else:
                    contact_loss = ss_labels_trunc.sum() * 0.0
            else:
                contact_loss = ss_labels_trunc.sum() * 0.0

            if save_probe_artifacts and contact_probs is not None:
                max_contact_len = contact_probs.shape[1]
                for i, seq in enumerate(sequences):
                    seq_len = int(lengths[i].item()) if lengths is not None else min(len(seq), max_contact_len)
                    seq_len = max(1, min(seq_len, max_contact_len))
                    artifact = {
                        "dataset_index": int(dataset_indices[i]) if i < len(dataset_indices) else -1,
                        "protein_id": str(protein_ids[i]) if i < len(protein_ids) else f"sample_{i}",
                        "family_key": str(family_keys[i]) if i < len(family_keys) else "unknown",
                        "sequence_length": seq_len,
                        "contact_probs": torch.nan_to_num(
                            contact_probs[i, :seq_len, :seq_len]
                            if contact_probs is not None
                            else torch.sigmoid(c_logits[i, :seq_len, :seq_len]),
                            nan=0.5, posinf=1.0, neginf=0.0,
                        ).clamp(0.0, 1.0).detach().cpu().to(probe_artifact_torch_dtype),
                        "contact_probe_score_dtype": probe_artifact_score_dtype,
                    }
                    if contact_logits is not None:
                        artifact["contact_logits"] = contact_logits[i, :seq_len, :seq_len].detach().cpu().to(probe_artifact_torch_dtype)
                    if c_targets is not None:
                        artifact["contact_targets"] = c_targets[i, :seq_len, :seq_len].detach().cpu().to(torch.int8)
                    if c_valid is not None:
                        artifact["contact_valid_mask"] = c_valid[i, :seq_len, :seq_len].detach().cpu()
                    if c_bucket_masks is not None:
                        for bucket_name, bucket_mask in c_bucket_masks.items():
                            artifact[f"contact_{bucket_name}_range_mask"] = (
                                bucket_mask[i, :seq_len, :seq_len].detach().cpu()
                            )
                    probe_writer.add(artifact)

            turn_loss = ss_labels_trunc.sum() * 0.0
            if turn_enabled:
                turn_targets = {key: batch[key].to(device) for key in ("turn_presence_labels", "turn_type_labels", "turn_geometry_targets", "turn_geometry_mask", "turn_hbond_targets", "turn_hbond_mask", "turn_cis_targets", "turn_cis_mask")}
                if turn_cfg.get("dssp8_aux_enabled"):
                    turn_targets["dssp8_labels"] = batch["dssp8_labels"].to(device)
                if turn_cfg.get("classic_subtype_enabled"):
                    turn_targets["turn_classic_type_labels"] = batch["turn_classic_type_labels"].to(device)
                turn_loss, _ = compute_turn_multitask_loss(outputs, turn_targets, turn_cfg.get("loss_weights", {}))
                pm = confusion_metrics(outputs["turn_presence_logits"], turn_targets["turn_presence_labels"], 2)
                tm = confusion_metrics(outputs["turn_type_logits"], turn_targets["turn_type_labels"], len(TURN_TYPE_NAMES))
                turn_presence_cm += np.asarray(pm["confusion_matrix"], dtype=np.int64)
                turn_subtype_cm += np.asarray(tm["confusion_matrix"], dtype=np.int64)

                geometry_pred = outputs["turn_geometry"]
                geometry_true = turn_targets["turn_geometry_targets"]
                geometry_mask = turn_targets["turn_geometry_mask"].bool()
                window_shape = geometry_pred.shape[:-1]
                phi_pred = geometry_pred[..., :16].reshape(*window_shape, 8, 2)
                phi_true = geometry_true[..., :16].reshape(*window_shape, 8, 2)
                phi_mask = geometry_mask[..., :16].reshape(*window_shape, 8, 2).all(dim=-1)
                phi_error = periodic_angle_error_degrees(phi_pred, phi_true)
                if bool(phi_mask.any()):
                    turn_phi_psi_abs_deg_sum += float(phi_error[phi_mask].sum().item())
                    turn_phi_psi_angle_count += int(phi_mask.sum().item())
                omega_pred = geometry_pred[..., 17:23].reshape(*window_shape, 3, 2)
                omega_true = geometry_true[..., 17:23].reshape(*window_shape, 3, 2)
                omega_mask = geometry_mask[..., 17:23].reshape(*window_shape, 3, 2).all(dim=-1)
                omega_error = periodic_angle_error_degrees(omega_pred, omega_true)
                if bool(omega_mask.any()):
                    turn_omega_abs_deg_sum += float(omega_error[omega_mask].sum().item())
                    turn_omega_angle_count += int(omega_mask.sum().item())
                distance_mask = geometry_mask[..., 16]
                distance_error_a = (geometry_pred[..., 16] - geometry_true[..., 16]).abs() * 10.0
                if bool(distance_mask.any()):
                    turn_ca_distance_abs_a_sum += float(distance_error_a[distance_mask].sum().item())
                    turn_ca_distance_sq_a_sum += float(distance_error_a[distance_mask].square().sum().item())
                    turn_ca_distance_count += int(distance_mask.sum().item())
                hbond_mask = turn_targets["turn_hbond_mask"].bool()
                if bool(hbond_mask.any()):
                    hbond_true = turn_targets["turn_hbond_targets"][hbond_mask].long()
                    hbond_pred = (outputs["turn_hbond_logits"][hbond_mask] >= TURN_GEOMETRY_LOGIT_THRESHOLD).long()
                    turn_hbond_cm += torch.bincount(hbond_true * 2 + hbond_pred, minlength=4).reshape(2, 2).cpu().numpy()
                cis_mask = turn_targets["turn_cis_mask"].bool()
                for bond_index in range(CIS_BOND_COUNT):
                    bond_mask = cis_mask[..., bond_index]
                    if bool(bond_mask.any()):
                        cis_true = turn_targets["turn_cis_targets"][..., bond_index][bond_mask].long()
                        cis_pred = (outputs["turn_cis_logits"][..., bond_index][bond_mask] >= TURN_GEOMETRY_LOGIT_THRESHOLD).long()
                        turn_cis_cm[bond_index] += torch.bincount(cis_true * 2 + cis_pred, minlength=4).reshape(2, 2).cpu().numpy()
            loss = (ss_loss_weight * ss_loss) + (contact_loss_weight * contact_loss) + (turn_loss_weight * turn_loss)
            total_loss += loss.item()
            contact_total_loss += float(contact_loss.detach().item()) if isinstance(contact_loss, torch.Tensor) else float(contact_loss)
            total_turn_loss += float(turn_loss.detach().item()) if isinstance(turn_loss, torch.Tensor) else float(turn_loss)

            if ss_enabled and ss_logits is not None:
                valid = (ss_labels_trunc != -1) & mask_trunc
                correct = (pred_classes == ss_labels_trunc) & valid
                total_correct += correct.sum().item()
                total_valid += valid.sum().item()

                for c in range(num_classes):
                    true_c = (ss_labels_trunc == c) & valid
                    pred_c = (pred_classes == c) & valid
                    tp_c = true_c & pred_c
                    class_true[c] += true_c.sum().item()
                    class_pred[c] += pred_c.sum().item()
                    class_tp[c] += tp_c.sum().item()

                valid_pred = pred_classes[valid].detach().cpu().numpy().astype(np.int64)
                valid_label = ss_labels_trunc[valid].detach().cpu().numpy().astype(np.int64)
                np.add.at(ss_confusion, (valid_label, valid_pred), 1)
                batch_qseg = qseg_distortion_metrics(
                    ss_labels_trunc.detach().cpu().numpy().astype(np.int64),
                    pred_classes.detach().cpu().numpy().astype(np.int64),
                    valid.detach().cpu().numpy().astype(bool),
                    labels,
                    num_classes,
                )
                qseg_context_counts += np.asarray(batch_qseg["confusion_matrix"], dtype=np.int64)

                if num_classes in {5, 8}:
                    pred_3 = map_labels_to_ss3_array(valid_pred, num_classes)
                    label_3 = map_labels_to_ss3_array(valid_label, num_classes)
                    np.add.at(ss_confusion_3, (label_3, pred_3), 1)
                    for c in range(3):
                        true_c = (label_3 == c)
                        pred_c = (pred_3 == c)
                        tp_c = true_c & pred_c
                        class_true_3[c] += true_c.sum()
                        class_pred_3[c] += pred_c.sum()
                        class_tp_3[c] += tp_c.sum()

                # 分层统计：长度段 + family
                for i in range(ss_labels_trunc.shape[0]):
                    valid_i = valid[i]
                    if not bool(valid_i.any()):
                        continue
                    true_i = ss_labels_trunc[i][valid_i].detach().cpu().numpy().astype(np.int64)
                    pred_i = pred_classes[i][valid_i].detach().cpu().numpy().astype(np.int64)
                    seq_len = int(lengths[i].item()) if lengths is not None else int(valid_i.sum().item())
                    bucket = length_bucket_name(seq_len, length_bins)
                    if bucket not in length_stats:
                        length_stats[bucket] = init_group_stats(num_classes)
                    accumulate_group_stats(length_stats[bucket], true_i, pred_i, num_classes)

                    fam = str(family_keys[i]) if i < len(family_keys) else "unknown"
                    if fam not in family_stats:
                        family_stats[fam] = init_group_stats(num_classes)
                    accumulate_group_stats(family_stats[fam], true_i, pred_i, num_classes)
                    sample_stats = init_group_stats(num_classes)
                    accumulate_group_stats(sample_stats, true_i, pred_i, num_classes)
                    sample_summary = summarize_group_stats(sample_stats, labels)
                    batch_sample_metrics[i]["ss_accuracy"] = sample_summary.get("accuracy")
                    batch_sample_metrics[i]["ss_macro_f1"] = sample_summary.get("macro_f1")
                    batch_sample_metrics[i]["ss_class_metrics"] = sample_summary.get("class_metrics", {})
                    if num_classes in {5, 8}:
                        true_3 = map_labels_to_ss3_array(true_i, num_classes)
                        pred_3 = map_labels_to_ss3_array(pred_i, num_classes)
                        sample_stats_3 = init_group_stats(3)
                        accumulate_group_stats(sample_stats_3, true_3, pred_3, 3)
                        sample_summary_3 = summarize_group_stats(sample_stats_3, list(SS3_LABELS))
                        batch_sample_metrics[i]["ss3_accuracy"] = sample_summary_3.get("accuracy")
                        batch_sample_metrics[i]["ss3_macro_f1"] = sample_summary_3.get("macro_f1")
                        batch_sample_metrics[i]["ss3_class_metrics"] = sample_summary_3.get("class_metrics", {})
            per_protein_metrics.extend(batch_sample_metrics)

    accuracy = total_correct / max(1, total_valid)
    avg_loss = total_loss / max(1, len(test_loader))

    # 计算每个类别的 precision, recall, f1
    class_metrics = {}
    for c in range(num_classes):
        label = labels[c] if c < len(labels) else str(c)
        tp = class_tp[c]
        pred_c = class_pred[c]
        true_c = class_true[c]
        fp = pred_c - tp
        fn = true_c - tp
        tn = total_valid - tp - fp - fn
        class_accuracy = (tp + tn) / total_valid if total_valid > 0 else 0.0
        precision = tp / pred_c if pred_c > 0 else 0.0
        recall = tp / true_c if true_c > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        class_metrics[label] = {
            "accuracy": float(class_accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(true_c),
        }

    # 计算总体 (micro-average) precision, recall, f1
    total_tp = class_tp.sum()
    total_pred = class_pred.sum()
    total_true = class_true.sum()
    micro_precision = total_tp / total_pred if total_pred > 0 else 0.0
    micro_recall = total_tp / total_true if total_true > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                if (micro_precision + micro_recall) > 0 else 0.0)

    # 计算 macro-average precision, recall, f1
    valid_precisions = [class_metrics[labels[c]]["precision"] for c in range(num_classes) if class_true[c] > 0]
    valid_recalls = [class_metrics[labels[c]]["recall"] for c in range(num_classes) if class_true[c] > 0]
    macro_precision = np.mean(valid_precisions) if valid_precisions else 0.0
    macro_recall = np.mean(valid_recalls) if valid_recalls else 0.0
    macro_f1 = 2 * macro_precision * macro_recall / (macro_precision + macro_recall) if (macro_precision + macro_recall) > 0 else 0.0
    bi_support = {
        "B": int(class_true[labels.index("B")]) if "B" in labels else 0,
        "I": int(class_true[labels.index("I")]) if "I" in labels else 0,
    }
    bi_support["B_plus_I"] = bi_support["B"] + bi_support["I"]

    length_report = {}
    for name, stat in length_stats.items():
        summary = summarize_group_stats(stat, labels)
        if summary:
            length_report[name] = summary

    family_rows = []
    for family, stat in family_stats.items():
        summary = summarize_group_stats(stat, labels)
        if summary:
            summary["family"] = family
            family_rows.append(summary)
    family_rows.sort(key=lambda x: x.get("support", 0), reverse=True)
    family_top_k = int((config.get("evaluation", {}) or {}).get("family_top_k", 20))
    family_top = family_rows[:max(1, family_top_k)]
    if not ss_enabled:
        class_metrics = {}
        bi_support = {}
        length_report = {}
        family_top = []
    contact_metric_div = max(1.0, float(contact_metric_samples))
    contact_accuracy = float(contact_correct_pairs / max(1.0, contact_valid_pairs))
    contact_true_accuracy = float(contact_true_positive_pairs / max(1.0, contact_pos_pairs))
    contact_positive_precision = float(contact_true_positive_pairs / max(1.0, contact_pred_pos_pairs))
    contact_positive_recall = contact_true_accuracy
    denom = contact_positive_precision + contact_positive_recall
    contact_positive_f1 = (
        float(2.0 * contact_positive_precision * contact_positive_recall / denom)
        if denom > 0
        else 0.0
    )
    contact_metric_means = {
        key: float(value / contact_metric_div)
        for key, value in contact_metric_sums.items()
    }
    for default_key in [
        "contact_p_at_l",
        "contact_p_at_l2",
        "contact_p_at_l5",
        "contact_p_at_l10",
        "contact_ap",
        "contact_ap_short_range",
        "contact_ap_medium_range",
        "contact_ap_long_range",
    ]:
        contact_metric_means.setdefault(default_key, None)

    ss_information_index = information_index_from_confusion(ss_confusion)
    ss_confusion_metrics = classification_metrics_from_confusion(ss_confusion)
    ss_qseg_distortion = qseg_distortion_from_counts(qseg_context_counts, labels, num_classes)

    # 三分类准确率（对 Q8 / Q5 预测与标签做 H/E/C 映射后计算）
    result = {
        "metric_schema_version": 9 if turn_enabled else 6,
        "qseg_mapping_version": "dssp_q3_canonical_v1",
        "checkpoint": str(checkpoint_path),
        "data_dir": data_dir,
        "dataset_name": (
            ((config.get("evaluation", {}) or {}).get("dataset_name"))
            or Path(str(data_dir)).name
            or "unknown_dataset"
        ),
        "evaluation_split": split_name,
        ("test_samples" if split_name == "test" else "validation_samples"): len(test_ds),
        "split_fingerprint": split_fingerprint,
        "total_residues": int(total_valid),
        "accuracy": float(accuracy),
        "balanced_accuracy": ss_confusion_metrics["balanced_accuracy"],
        "mcc": ss_confusion_metrics["mcc"],
        "loss": float(avg_loss),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "bi_support": bi_support,
        "stratified_length": length_report,
        "stratified_family_top": family_top,
        "class_metrics": class_metrics,
        "confusion_matrix": {"labels": labels, "matrix": ss_confusion.tolist()},
        "information_index": ss_information_index,
        "qseg_distortion": ss_qseg_distortion,
        "per_protein_metrics": per_protein_metrics,
        "contact_loss": float(contact_total_loss / max(1, len(test_loader))),
        "contact_loss_config": contact_loss_cfg,
        "contact_accuracy": contact_accuracy,
        "contact_true_accuracy": contact_true_accuracy,
        "contact_true_pairs": float(contact_pos_pairs),
        "contact_valid_pairs": float(contact_valid_pairs),
        "contact_pos_pairs": float(contact_pos_pairs),
        "contact_true_positive_pairs": float(contact_true_positive_pairs),
        "contact_pred_positive_pairs": float(contact_pred_pos_pairs),
        "contact_positive_precision": contact_positive_precision,
        "contact_positive_recall": contact_positive_recall,
        "contact_positive_f1": contact_positive_f1,
        "contact_threshold_metrics": summarize_contact_threshold_counts(
            contact_threshold_counts,
            bucket_names=(contact_eval_cfg.get("range_buckets") or {}).keys(),
            thresholds=contact_eval_cfg.get("probability_thresholds"),
        ),
        "contact_metric_semantics": contact_metric_semantics(),
        "timestamp": datetime.now().isoformat(),
    }
    result.update(contact_metric_means)
    if ss_enabled and num_classes in {5, 8}:
        total_true_3 = class_true_3.sum()
        total_tp_3 = class_tp_3.sum()
        accuracy_3 = total_tp_3 / total_true_3 if total_true_3 > 0 else 0.0

        # 三分类 precision, recall, f1
        class_metrics_3 = {}
        for c in range(3):
            tp = class_tp_3[c]
            pred_c = class_pred_3[c]
            true_c = class_true_3[c]
            fp = pred_c - tp
            fn = true_c - tp
            tn = total_true_3 - tp - fp - fn
            class_accuracy = (tp + tn) / total_true_3 if total_true_3 > 0 else 0.0
            precision = tp / pred_c if pred_c > 0 else 0.0
            recall = tp / true_c if true_c > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            class_metrics_3[SS3_LABELS[c]] = {
                "accuracy": float(class_accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": int(true_c),
            }

        # 三分类 micro/macro
        micro_p3 = class_tp_3.sum() / class_pred_3.sum() if class_pred_3.sum() > 0 else 0.0
        micro_r3 = class_tp_3.sum() / class_true_3.sum() if class_true_3.sum() > 0 else 0.0
        micro_f1_3 = 2 * micro_p3 * micro_r3 / (micro_p3 + micro_r3) if (micro_p3 + micro_r3) > 0 else 0.0
        macro_p3 = np.mean([class_metrics_3[l]["precision"] for l in SS3_LABELS])
        macro_r3 = np.mean([class_metrics_3[l]["recall"] for l in SS3_LABELS])
        macro_f1_3 = 2 * macro_p3 * macro_r3 / (macro_p3 + macro_r3) if (macro_p3 + macro_r3) > 0 else 0.0

        confusion_metrics_3 = classification_metrics_from_confusion(ss_confusion_3)
        result["accuracy_3class"] = float(accuracy_3)
        result["balanced_accuracy_3class"] = confusion_metrics_3["balanced_accuracy"]
        result["mcc_3class"] = confusion_metrics_3["mcc"]
        result["micro_precision_3class"] = float(micro_p3)
        result["micro_recall_3class"] = float(micro_r3)
        result["micro_f1_3class"] = float(micro_f1_3)
        result["macro_precision_3class"] = float(macro_p3)
        result["macro_recall_3class"] = float(macro_r3)
        result["macro_f1_3class"] = float(macro_f1_3)
        result["class_metrics_3class"] = class_metrics_3
        result["confusion_matrix_3class"] = {"labels": list(SS3_LABELS), "matrix": ss_confusion_3.tolist()}
        result["information_index_3class"] = information_index_from_confusion(ss_confusion_3)

    if turn_enabled:
        def _turn_summary(cm):
            return summarize_confusion_matrix(cm)
        result["turn_loss"] = float(total_turn_loss / max(1, len(test_loader)))
        result["turn_presence_metrics"] = _turn_summary(turn_presence_cm)
        subtype_report=_turn_summary(turn_subtype_cm); subtype_report["class_names"]=list(TURN_TYPE_NAMES)
        result["turn_subtype_metrics"] = subtype_report
        result["turn_geometry_schema_version"] = 2
        result["turn_geometry_metrics"] = {
            "representation": "sin_cos_angle_pairs_plus_scaled_ca_i_i3_distance",
            "geometry_target_dim": 23,
            "phi_psi_mean_absolute_error_degrees": (turn_phi_psi_abs_deg_sum / turn_phi_psi_angle_count) if turn_phi_psi_angle_count else None,
            "phi_psi_angle_pair_count": turn_phi_psi_angle_count,
            "omega_mean_absolute_error_degrees": (turn_omega_abs_deg_sum / turn_omega_angle_count) if turn_omega_angle_count else None,
            "omega_angle_pair_count": turn_omega_angle_count,
            "ca_i_i3_mean_absolute_error_angstrom": (turn_ca_distance_abs_a_sum / turn_ca_distance_count) if turn_ca_distance_count else None,
            "ca_i_i3_rmse_angstrom": float(np.sqrt(turn_ca_distance_sq_a_sum / turn_ca_distance_count)) if turn_ca_distance_count else None,
            "ca_i_i3_count": turn_ca_distance_count,
            "distance_target_scale_angstrom": 10.0,
        }
        cis_bond_reports = []
        for i in range(CIS_BOND_COUNT):
            cis_summary = summarize_confusion_matrix(turn_cis_cm[i])
            positive = cis_summary["class_metrics"][1]
            cis_bond_reports.append({
                "bond_index_in_window": i,
                "confusion_matrix": cis_summary["confusion_matrix"],
                "n": cis_summary["n"],
                "precision_cis": positive["precision"],
                "recall_cis": positive["recall"],
                "f1_cis": positive["f1"],
                "true_cis_support": positive["support_true"],
                "predicted_cis_support": positive["support_predicted"],
            })
        result["turn_cis_peptide_metrics"] = {
            "label_definition": "true=cis, false=trans; only explicitly adjudicated coordinate-derived flags are scored",
            "prediction_threshold_space": "logit",
            "prediction_threshold_logit": TURN_GEOMETRY_LOGIT_THRESHOLD,
            "equivalent_probability_threshold": 0.5,
            "threshold_selection": "fixed zero-logit default; not validation-optimized",
            "bonds": cis_bond_reports,
            "total_n": int(turn_cis_cm.sum()),
        }
        hbond_summary = summarize_confusion_matrix(turn_hbond_cm)
        hbond_positive = hbond_summary["class_metrics"][1]
        result["turn_hbond_i_i3_metrics"] = {
            "threshold": TURN_GEOMETRY_LOGIT_THRESHOLD,
            "threshold_space": "logit",
            "equivalent_probability_threshold": 0.5,
            "threshold_selection": "fixed zero-logit default; not validation-optimized",
            "confusion_matrix": hbond_summary["confusion_matrix"],
            "n": hbond_summary["n"],
            "precision_positive": hbond_positive["precision"],
            "recall_positive": hbond_positive["recall"],
            "f1_positive": hbond_positive["f1"],
            "true_positive_support": hbond_positive["support_true"],
            "predicted_positive_support": hbond_positive["support_predicted"],
        }
        if turn_cfg.get("freeze_inactive_heads", False):
            report_keys = {"presence":"turn_presence_metrics","subtype":"turn_subtype_metrics",
                           "geometry":"turn_geometry_metrics","hbond":"turn_hbond_i_i3_metrics",
                           "cis":"turn_cis_peptide_metrics"}
            for task, key in report_keys.items():
                if not turn_cfg["loss_weights"].get(task):
                    result.pop(key, None)
    if window_export is not None:
        result["turn_window_receipt"] = window_export.finalize()
    if residue_artifact_writer is not None:
        residue_manifest = residue_artifact_writer.finalize()
        result["ss_prediction_artifacts_file"] = str(residue_artifact_writer.index_path)
        result["ss_prediction_artifacts_format"] = residue_manifest["format"]
        result["ss_prediction_artifacts_samples"] = residue_manifest["samples"]
    if probe_writer is not None:
        probe_manifest = probe_writer.finalize()
        result["contact_probe_artifacts_file"] = str(probe_writer.index_path)
        result["contact_probe_artifacts_format"] = probe_manifest["format"]
        result["contact_probe_artifacts_samples"] = probe_manifest["samples"]
        result["contact_probe_artifacts_shards"] = len(probe_manifest["shards"])

    return result


def main():
    parser = argparse.ArgumentParser(description="二级结构预测模型评估 (v2 LoRA)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str,
                        default="ss_prediction/checkpoints/esm2_3b_lora/best_model.pt")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        print(f"错误: 配置文件不存在 {config_path}")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / args.checkpoint
    if not checkpoint_path.exists():
        print(f"错误: checkpoint 不存在 {checkpoint_path}")
        sys.exit(1)

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"使用设备: {device}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    output_path = (Path(args.output) if args.output
                   else config_path.parent.parent / "eval_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"配置: {config_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"数据目录: {resolve_project_path(config.get('data', {}).get('data_dir'))}\n")

    results = run_evaluation(config, checkpoint_path, output_path, device)

    print("=" * 60)
    print("二级结构预测评估结果")
    print("=" * 60)
    print(f"  评估拆分: {results['evaluation_split']}，样本数: {results.get('validation_samples', results.get('test_samples'))}")
    print(f"  总残基数:     {results['total_residues']}")
    if results.get("class_metrics"):
        print(f"  整体准确率:   {results['accuracy']:.4f}")
        print(f"  损失:         {results['loss']:.4f}")
    else:
        print(f"  Contact 损失: {results.get('contact_loss', 0.0):.4f}")
    if results.get("contact_ap_long_range") is not None:
        print(
            "  Contact:      "
            f"P@L={results.get('contact_p_at_l', 0.0):.4f}  "
            f"P@L/2={results.get('contact_p_at_l2', 0.0):.4f}  "
            f"P@L/5={results.get('contact_p_at_l5', 0.0):.4f}  "
            f"AP-LR={results.get('contact_ap_long_range', 0.0):.4f}"
        )
        print(
            "  Contact真值:  "
            f"True={results.get('contact_true_pairs', results.get('contact_pos_pairs', 0.0)):.0f}  "
            f"TP={results.get('contact_true_positive_pairs', 0.0):.0f}  "
            f"TrueAcc={results.get('contact_true_accuracy', 0.0):.4f}  "
            f"Prec={results.get('contact_positive_precision', 0.0):.4f}"
        )
    if "contact_probe_artifacts_file" in results:
        print(
            "  Probe Artifacts: "
            f"{results.get('contact_probe_artifacts_samples', 0)} samples -> "
            f"{results['contact_probe_artifacts_file']}"
        )
    if results.get("class_metrics"):
        print(f"\n  总体指标:")
        print(f"    Micro:  P={results['micro_precision']:.4f}  R={results['micro_recall']:.4f}  F1={results['micro_f1']:.4f}")
        print(f"    Macro:  P={results['macro_precision']:.4f}  R={results['macro_recall']:.4f}  F1={results['macro_f1']:.4f}")
    if results.get("bi_support"):
        bs = results["bi_support"]
        print(f"  B/I 支撑数: B={bs.get('B', 0)}  I={bs.get('I', 0)}  B+I={bs.get('B_plus_I', 0)}")
    if results.get("class_metrics"):
        print(f"\n  各类指标:")
        print(f"    {'类别':<4} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        print(f"    {'-'*4} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        for label, metrics in results["class_metrics"].items():
            print(f"    {label:<4} {metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1']:>10.4f} {metrics['support']:>10}")
    length_report = results.get("stratified_length", {})
    if length_report:
        print("\n  长度分层:")
        for bucket, m in length_report.items():
            bi = m.get("bi_support", {})
            print(
                f"    {bucket:<10} acc={m.get('accuracy', 0.0):.4f} "
                f"macro_f1={m.get('macro_f1', 0.0):.4f} support={m.get('support', 0)} "
                f"B+I={bi.get('B_plus_I', 0)}"
            )
    fam_top = results.get("stratified_family_top", [])
    if fam_top:
        print("\n  家族分层 Top:")
        for row in fam_top[:10]:
            bi = row.get("bi_support", {})
            print(
                f"    {row.get('family', 'unknown'):<12} "
                f"acc={row.get('accuracy', 0.0):.4f} "
                f"macro_f1={row.get('macro_f1', 0.0):.4f} "
                f"support={row.get('support', 0)} "
                f"B+I={bi.get('B_plus_I', 0)}"
            )
    if "accuracy_3class" in results:
        print(f"\n  三分类 (H/E/C 映射): 整体准确率 {results['accuracy_3class']:.4f}")
        print(f"  三分类总体指标:")
        print(f"    Micro:  P={results['micro_precision_3class']:.4f}  R={results['micro_recall_3class']:.4f}  F1={results['micro_f1_3class']:.4f}")
        print(f"    Macro:  P={results['macro_precision_3class']:.4f}  R={results['macro_recall_3class']:.4f}  F1={results['macro_f1_3class']:.4f}")
        print(f"  各类指标 (3 类):")
        print(f"    {'类别':<4} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        print(f"    {'-'*4} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        for label in SS3_LABELS:
            m = results["class_metrics_3class"].get(label, {})
            print(f"    {label:<4} {m.get('precision', 0):>10.4f} {m.get('recall', 0):>10.4f} {m.get('f1', 0):>10.4f} {m.get('support', 0):>10}")
    print("=" * 60)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
