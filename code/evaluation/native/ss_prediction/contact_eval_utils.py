from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _normalize_bucket_bounds(value) -> Optional[Tuple[int, Optional[int]]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    lo = int(value[0])
    hi_raw = value[1]
    hi = None if hi_raw is None else int(hi_raw)
    return lo, hi


def _normalize_topk_specs(values: Optional[Iterable]) -> List[Dict[str, object]]:
    specs: List[Dict[str, object]] = []
    raw_values = list(values or ["L", "L/2", "L/5"])
    seen = set()
    for raw in raw_values:
        text = str(raw).strip().lower().replace(" ", "")
        if not text:
            continue
        if text == "l":
            suffix = "p_at_l"
            denom = 1
        elif text in {"l/2", "l2"}:
            suffix = "p_at_l2"
            denom = 2
        elif text in {"l/5", "l5"}:
            suffix = "p_at_l5"
            denom = 5
        elif text in {"l/10", "l10"}:
            suffix = "p_at_l10"
            denom = 10
        elif text.startswith("l/"):
            denom = max(1, int(text.split("/", 1)[1]))
            suffix = f"p_at_l{denom}"
        else:
            denom = max(1, int(text))
            suffix = f"p_at_{denom}"
        if suffix in seen:
            continue
        seen.add(suffix)
        specs.append({"raw": raw, "suffix": suffix, "denom": denom})
    return specs or [{"raw": "L", "suffix": "p_at_l", "denom": 1}]


def _normalize_probability_thresholds(values: Optional[Iterable]) -> List[float]:
    thresholds: List[float] = []
    seen = set()
    for raw in list(values or [0.5]):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        value = min(1.0, max(0.0, value))
        key = round(value, 6)
        if key in seen:
            continue
        seen.add(key)
        thresholds.append(float(key))
    return thresholds or [0.5]


def _format_threshold_key(threshold: float) -> str:
    text = f"{float(threshold):.4f}".rstrip("0").rstrip(".")
    if "." not in text:
        text = f"{text}.0"
    return text


def resolve_contact_eval_config(config: dict, attention_contact_cfg: Optional[dict] = None) -> Dict[str, object]:
    ac = attention_contact_cfg if attention_contact_cfg is not None else (config.get("attention_contact", {}) or {})
    v2 = config.get("contact_eval_v2", {}) or {}
    enabled = bool(v2.get("enabled", False))

    min_seq_sep = int(ac.get("min_seq_sep", 6))
    long_min_seq_sep = int(ac.get("long_range_min_seq_sep", 24))

    buckets = OrderedDict()
    bucket_cfg = v2.get("sequence_separation_buckets", None)
    if isinstance(bucket_cfg, dict) and bucket_cfg:
        for name, bounds in bucket_cfg.items():
            normalized = _normalize_bucket_bounds(bounds)
            if normalized is not None:
                buckets[str(name).strip().lower()] = normalized
    if not buckets:
        short_hi = min(11, max(min_seq_sep, long_min_seq_sep - 1))
        medium_lo = max(min_seq_sep, 12)
        medium_hi = max(medium_lo, long_min_seq_sep - 1)
        if min_seq_sep <= short_hi:
            buckets["short"] = (min_seq_sep, short_hi)
        if medium_lo <= medium_hi and medium_lo < long_min_seq_sep:
            buckets["medium"] = (medium_lo, medium_hi)
        buckets["long"] = (long_min_seq_sep, None)
    if "long" not in buckets:
        buckets["long"] = (long_min_seq_sep, None)

    topk_specs = _normalize_topk_specs(
        v2.get("topk_ratios", ["L", "L/2", "L/5", "L/10"] if enabled else ["L", "L/2", "L/5"])
    )
    selection_buckets = [
        str(x).strip().lower()
        for x in v2.get("selection_uses_buckets", ["medium", "long"] if enabled else ["long"])
        if str(x).strip()
    ]
    if not selection_buckets:
        selection_buckets = ["long"]

    return {
        "enabled": enabled,
        "min_seq_sep": min_seq_sep,
        "long_range_min_seq_sep": long_min_seq_sep,
        "topk_specs": topk_specs,
        "probability_thresholds": _normalize_probability_thresholds(
            v2.get("probability_thresholds", [0.3, 0.5, 0.7])
        ),
        "range_buckets": buckets,
        "selection_uses_buckets": selection_buckets,
    }


def build_contact_targets_from_coords(
    coords: torch.Tensor,
    threshold: float = 8.0,
    min_seq_sep: int = 6,
    require_nonzero: bool = False,
    range_buckets: Optional[Dict[str, Tuple[int, Optional[int]]]] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    if coords is None:
        return None, None, None
    if coords.ndim != 3 or coords.shape[-1] != 3:
        return None, None, None

    finite = torch.isfinite(coords).all(dim=-1)
    if require_nonzero:
        finite = finite & (coords.abs().sum(dim=-1) > 1e-6)
    if not bool(finite.any()):
        return None, None, None

    safe = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    dists = torch.cdist(safe, safe)
    seq_len = coords.shape[1]
    idx = torch.arange(seq_len, device=coords.device)
    seq_sep = (idx[None, :, None] - idx[None, None, :]).abs()

    pair_valid = finite[:, :, None] & finite[:, None, :]
    valid_mask = pair_valid & (seq_sep >= max(0, min_seq_sep))

    targets = torch.full((coords.shape[0], seq_len, seq_len), -1.0, dtype=torch.float32, device=coords.device)
    pos = valid_mask & (dists < threshold)
    neg = valid_mask & (dists >= threshold)
    targets[pos] = 1.0
    targets[neg] = 0.0

    bucket_masks: Dict[str, torch.Tensor] = {}
    for bucket_name, bounds in (range_buckets or {}).items():
        lo, hi = bounds
        bucket_mask = pair_valid & (seq_sep >= max(min_seq_sep, lo))
        if hi is not None:
            bucket_mask = bucket_mask & (seq_sep <= hi)
        bucket_masks[bucket_name] = bucket_mask
    return targets, valid_mask, bucket_masks


SUPPORTED_CONTACT_LOSS_TYPES = ("bce", "bce_focal")

# compute_contact_ranking_metrics 在结果里附带的样本计数 key。
# 它是加权累加的权重，不是一个指标；调用方汇总时必须排除。
CONTACT_RANKING_SAMPLE_COUNT_KEY = "contact_eval_num_samples"

# 不参与"当作指标求平均"的 key。
CONTACT_RANKING_NON_METRIC_KEYS = (
    "contact_eval_breakdown",
    CONTACT_RANKING_SAMPLE_COUNT_KEY,
)

# 历史 key 的真实语义。这些名字看起来是"全 pair"口径，实际取自 long bucket
# （seq_sep >= 24），保留是为了兼容早期结果文件；新代码应直接使用带 bucket 前缀的 key。
CONTACT_LEGACY_METRIC_SEMANTICS = {
    "contact_p_at_l": "alias of contact_long_p_at_l (long bucket only)",
    "contact_p_at_l2": "alias of contact_long_p_at_l2 (long bucket only)",
    "contact_p_at_l5": "alias of contact_long_p_at_l5 (long bucket only)",
    "contact_p_at_l10": "alias of contact_long_p_at_l10 (long bucket only)",
    "contact_ap_long_range": "average precision over the long bucket only",
    "contact_ap": "average precision over the 'all' bucket (every supervised pair)",
}


def contact_metric_semantics() -> Dict[str, object]:
    """Machine-readable notes so result files state their own metric conventions."""
    return {
        "pair_counting": "upper_triangle_unique_pairs",
        "ranking_reduction": "per_protein_mean",
        "legacy_aliases": dict(CONTACT_LEGACY_METRIC_SEMANTICS),
    }


def compute_contact_loss(
    contact_logits: Optional[torch.Tensor],
    contact_targets: Optional[torch.Tensor],
    loss_type: str = "bce",
    focal_gamma: float = 2.0,
    positive_class_reweight: bool = True,
    range_bucket_masks: Optional[Dict[str, torch.Tensor]] = None,
    distance_bucket_loss_weights: Optional[Dict[str, float]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Canonical contact loss shared by training and evaluation.

    Both ``train.py`` and ``evaluate.py`` must call this so the reported
    ``contact_loss`` is comparable across scripts. Supervised pairs are those with
    ``target >= 0``; ``-1`` marks pairs excluded by ``min_seq_sep`` or by missing
    coordinates.
    """
    mode = str(loss_type).strip().lower()
    if mode not in SUPPORTED_CONTACT_LOSS_TYPES:
        raise ValueError(
            f"contact loss_type={loss_type} 不支持，仅支持 {list(SUPPORTED_CONTACT_LOSS_TYPES)}"
        )

    empty_logs = {"contact_valid_pairs": 0.0, "contact_pos_pairs": 0.0}
    if contact_logits is None or contact_targets is None:
        return torch.zeros((), device=device), dict(empty_logs)

    finite = torch.isfinite(contact_logits) & torch.isfinite(contact_targets)
    valid = (contact_targets >= 0.0) & finite
    if not bool(valid.any()):
        return contact_logits.sum() * 0.0, dict(empty_logs)

    logits_v = torch.nan_to_num(contact_logits[valid], nan=0.0, posinf=20.0, neginf=-20.0)
    targets_v = torch.nan_to_num(
        contact_targets[valid], nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    pos_count = float(targets_v.sum().item())
    neg_count = float(targets_v.numel()) - pos_count
    logs = {
        "contact_valid_pairs": float(valid.sum().item()),
        "contact_pos_pairs": float(pos_count),
    }

    pos_weight = None
    if positive_class_reweight and pos_count > 0:
        pos_weight_value = max(1.0, neg_count / max(1.0, pos_count))
        pos_weight = torch.tensor(pos_weight_value, device=logits_v.device, dtype=logits_v.dtype)

    pair_weights = torch.ones_like(targets_v)
    normalized_bucket_weights = {
        str(name).strip().lower(): float(weight)
        for name, weight in (distance_bucket_loss_weights or {}).items()
    }
    for name, bucket_mask in (range_bucket_masks or {}).items():
        weight = normalized_bucket_weights.get(str(name).strip().lower(), 1.0)
        if weight < 0:
            raise ValueError(f"distance bucket weight for {name} must be non-negative")
        if weight != 1.0:
            pair_weights[bucket_mask[valid].bool()] = weight
    logs["contact_weighted_pairs"] = float(pair_weights.sum().item())
    for name, weight in normalized_bucket_weights.items():
        logs[f"contact_loss_weight_{name}"] = float(weight)

    if mode == "bce_focal":
        bce = F.binary_cross_entropy_with_logits(logits_v, targets_v, reduction="none")
        probs = torch.sigmoid(logits_v)
        pt = probs * targets_v + (1.0 - probs) * (1.0 - targets_v)
        focal = (1.0 - pt).pow(max(0.0, float(focal_gamma)))
        loss_vec = focal * bce
        if pos_weight is not None:
            loss_vec = torch.where(targets_v > 0.5, loss_vec * pos_weight, loss_vec)
        loss = (loss_vec * pair_weights).sum() / pair_weights.sum().clamp_min(1.0)
    else:
        loss_vec = F.binary_cross_entropy_with_logits(
            logits_v, targets_v, reduction="none", pos_weight=pos_weight
        )
        loss = (loss_vec * pair_weights).sum() / pair_weights.sum().clamp_min(1.0)

    if not torch.isfinite(loss):
        return logits_v.sum() * 0.0, logs
    return loss, logs


def resolve_contact_loss_config(config: dict) -> Dict[str, object]:
    """Read the multi_task block that parameterizes :func:`compute_contact_loss`."""
    mt = config.get("multi_task", {}) or {}
    return {
        "loss_type": str(mt.get("loss_type", "bce")).strip().lower(),
        "focal_gamma": float(mt.get("focal_gamma", 2.0)),
        "positive_class_reweight": bool(mt.get("positive_class_reweight", True)),
        "distance_bucket_loss_weights": {
            str(name).strip().lower(): float(weight)
            for name, weight in (mt.get("distance_bucket_loss_weights", {}) or {}).items()
        },
    }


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


def _bucket_flat_prefix(bucket_name: str) -> str:
    return f"contact_{bucket_name.strip().lower()}"


def _bucket_ap_key(bucket_name: str) -> str:
    bucket = bucket_name.strip().lower()
    if bucket == "all":
        return "contact_ap"
    return f"contact_ap_{bucket}_range"


def _ordered_bucket_masks(
    valid_mask: torch.Tensor,
    range_bucket_masks: Optional[Dict[str, torch.Tensor]] = None,
) -> "OrderedDict[str, torch.Tensor]":
    bucket_masks = OrderedDict()
    bucket_masks["all"] = valid_mask
    for name, mask in (range_bucket_masks or {}).items():
        bucket_masks[str(name).strip().lower()] = mask
    return bucket_masks


def init_contact_threshold_counts(
    bucket_names: Optional[Iterable[str]] = None,
    thresholds: Optional[Iterable] = None,
) -> "OrderedDict[str, OrderedDict[str, Dict[str, float]]]":
    threshold_values = _normalize_probability_thresholds(thresholds)
    ordered_bucket_names: List[str] = ["all"]
    seen_buckets = {"all"}
    for raw in bucket_names or []:
        name = str(raw).strip().lower()
        if not name or name in seen_buckets:
            continue
        seen_buckets.add(name)
        ordered_bucket_names.append(name)

    counts: "OrderedDict[str, OrderedDict[str, Dict[str, float]]]" = OrderedDict()
    for bucket_name in ordered_bucket_names:
        bucket_counts: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
        for threshold in threshold_values:
            key = _format_threshold_key(threshold)
            bucket_counts[key] = {
                "threshold": float(threshold),
                "valid_pairs": 0.0,
                "positive_pairs": 0.0,
                "predicted_positive_pairs": 0.0,
                "true_positive_pairs": 0.0,
                "correct_pairs": 0.0,
            }
        counts[bucket_name] = bucket_counts
    return counts


def compute_contact_threshold_counts(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    range_bucket_masks: Optional[Dict[str, torch.Tensor]] = None,
    thresholds: Optional[Iterable] = None,
) -> "OrderedDict[str, OrderedDict[str, Dict[str, float]]]":
    bucket_masks = _ordered_bucket_masks(valid_mask, range_bucket_masks)
    threshold_values = _normalize_probability_thresholds(thresholds)
    counts = init_contact_threshold_counts(bucket_masks.keys(), threshold_values)

    batch_size, seq_len, _ = probs.shape
    # 同 compute_contact_ranking_metrics: 每 batch 一次 device->host 传输。
    probs_np = probs.detach().float().cpu().numpy()
    targets_np = targets.detach().float().cpu().numpy()
    tri_np = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    bucket_masks_np = {
        bucket_name: mask.detach().cpu().numpy() for bucket_name, mask in bucket_masks.items()
    }

    for i in range(batch_size):
        for bucket_name, mask_np in bucket_masks_np.items():
            active_mask = mask_np[i] & tri_np
            if not active_mask.any():
                continue

            scores = probs_np[i][active_mask]
            labels = (targets_np[i][active_mask] > 0.5)

            valid_pairs = float(labels.size)
            positive_pairs = float(labels.sum())
            for threshold in threshold_values:
                threshold_key = _format_threshold_key(threshold)
                pred = scores >= float(threshold)
                predicted_pairs = float(pred.sum())
                true_positive_pairs = float(np.logical_and(pred, labels).sum())
                correct_pairs = float((pred == labels).sum())
                bucket_stats = counts[bucket_name][threshold_key]
                bucket_stats["valid_pairs"] += valid_pairs
                bucket_stats["positive_pairs"] += positive_pairs
                bucket_stats["predicted_positive_pairs"] += predicted_pairs
                bucket_stats["true_positive_pairs"] += true_positive_pairs
                bucket_stats["correct_pairs"] += correct_pairs

    return counts


def accumulate_contact_threshold_counts(
    total: Optional["OrderedDict[str, OrderedDict[str, Dict[str, float]]]"],
    update: Optional["OrderedDict[str, OrderedDict[str, Dict[str, float]]]"],
) -> "OrderedDict[str, OrderedDict[str, Dict[str, float]]]":
    if update is None:
        return total if total is not None else OrderedDict()
    if total is None:
        total = init_contact_threshold_counts(update.keys(), [])
        for bucket_name, bucket_stats in update.items():
            total[bucket_name] = OrderedDict(
                (threshold_key, dict(stats)) for threshold_key, stats in bucket_stats.items()
            )
        return total

    for bucket_name, bucket_stats in update.items():
        if bucket_name not in total:
            total[bucket_name] = OrderedDict(
                (threshold_key, dict(stats)) for threshold_key, stats in bucket_stats.items()
            )
            continue
        for threshold_key, stats in bucket_stats.items():
            if threshold_key not in total[bucket_name]:
                total[bucket_name][threshold_key] = dict(stats)
                continue
            for key, value in stats.items():
                if key == "threshold":
                    total[bucket_name][threshold_key][key] = float(value)
                else:
                    total[bucket_name][threshold_key][key] += float(value)
    return total


def summarize_contact_threshold_counts(
    counts: Optional["OrderedDict[str, OrderedDict[str, Dict[str, float]]]"],
    bucket_names: Optional[Iterable[str]] = None,
    thresholds: Optional[Iterable] = None,
) -> Dict[str, object]:
    resolved_counts = counts or init_contact_threshold_counts(bucket_names, thresholds)
    threshold_values = _normalize_probability_thresholds(thresholds)
    bucket_summary: "OrderedDict[str, OrderedDict[str, Dict[str, float]]]" = OrderedDict()

    for bucket_name, bucket_stats in resolved_counts.items():
        threshold_summary: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
        for threshold in threshold_values:
            threshold_key = _format_threshold_key(threshold)
            raw = bucket_stats.get(threshold_key, {})
            valid_pairs = float(raw.get("valid_pairs", 0.0))
            positive_pairs = float(raw.get("positive_pairs", 0.0))
            predicted_pairs = float(raw.get("predicted_positive_pairs", 0.0))
            true_positive_pairs = float(raw.get("true_positive_pairs", 0.0))
            correct_pairs = float(raw.get("correct_pairs", 0.0))
            precision = float(true_positive_pairs / max(1.0, predicted_pairs))
            recall = float(true_positive_pairs / max(1.0, positive_pairs))
            denom = precision + recall
            threshold_summary[threshold_key] = {
                "threshold": float(threshold),
                "valid_pairs": valid_pairs,
                "positive_pairs": positive_pairs,
                "predicted_positive_pairs": predicted_pairs,
                "true_positive_pairs": true_positive_pairs,
                "correct_pairs": correct_pairs,
                "accuracy": float(correct_pairs / max(1.0, valid_pairs)),
                "precision": precision,
                "recall": recall,
                "f1": float(2.0 * precision * recall / denom) if denom > 0.0 else 0.0,
            }
        bucket_summary[bucket_name] = threshold_summary

    return {
        "pair_counting": "upper_triangle_unique_pairs",
        "thresholds": [float(x) for x in threshold_values],
        "buckets": bucket_summary,
    }


def compute_contact_ranking_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    lengths: Optional[torch.Tensor],
    range_bucket_masks: Optional[Dict[str, torch.Tensor]] = None,
    topk_specs: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, object]:
    bucket_masks = _ordered_bucket_masks(valid_mask, range_bucket_masks)

    specs = topk_specs or _normalize_topk_specs(["L", "L/2", "L/5"])
    batch_size, seq_len, _ = probs.shape
    bucket_topk_scores = {
        bucket_name: {str(spec["suffix"]): [] for spec in specs}
        for bucket_name in bucket_masks
    }
    bucket_ap_scores = {bucket_name: [] for bucket_name in bucket_masks}

    # 每个 batch 只做一次 device->host 传输，避免在 (sample, bucket) 双层循环里
    # 反复调用 .cpu()。后续仍使用旧版的 NumPy 排序/均值，计算口径不变。
    probs_np = probs.detach().float().cpu().numpy()
    targets_np = targets.detach().float().cpu().numpy()
    tri_np = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    bucket_masks_np = {
        bucket_name: mask.detach().cpu().numpy() for bucket_name, mask in bucket_masks.items()
    }
    lengths_np = lengths.detach().cpu().numpy() if lengths is not None else None

    for i in range(batch_size):
        eff_len = int(lengths_np[i]) if lengths_np is not None else seq_len
        eff_len = max(1, min(eff_len, seq_len))

        for bucket_name, mask_np in bucket_masks_np.items():
            active_mask = mask_np[i] & tri_np
            scores = probs_np[i][active_mask]
            labels = targets_np[i][active_mask]
            bucket_ap_scores[bucket_name].append(average_precision_from_scores(labels, scores))

            if scores.size == 0:
                for spec in specs:
                    bucket_topk_scores[bucket_name][str(spec["suffix"])].append(0.0)
                continue

            order = np.argsort(-scores)
            sorted_labels = labels[order]
            for spec in specs:
                suffix = str(spec["suffix"])
                denom = int(spec["denom"])
                k = eff_len if denom <= 1 else max(1, eff_len // denom)
                k = max(1, min(int(k), sorted_labels.size))
                bucket_topk_scores[bucket_name][suffix].append(
                    float(sorted_labels[:k].mean()) if k > 0 else 0.0
                )

    result: Dict[str, object] = {}
    breakdown: Dict[str, Dict[str, float]] = {}
    for bucket_name in bucket_masks:
        bucket_summary: Dict[str, float] = {}
        for spec in specs:
            suffix = str(spec["suffix"])
            values = bucket_topk_scores[bucket_name][suffix]
            score = float(np.mean(values)) if values else 0.0
            bucket_summary[suffix] = score
            if bucket_name == "all":
                result[f"contact_all_{suffix}"] = score
            else:
                result[f"{_bucket_flat_prefix(bucket_name)}_{suffix}"] = score
        ap_key = _bucket_ap_key(bucket_name)
        ap_score = float(np.mean(bucket_ap_scores[bucket_name])) if bucket_ap_scores[bucket_name] else 0.0
        bucket_summary["ap"] = ap_score
        result[ap_key] = ap_score
        breakdown[bucket_name] = bucket_summary

    result["contact_eval_breakdown"] = breakdown
    # 本 batch 贡献的蛋白数。每个 bucket 对每条样本都恰好 append 一次（空 bucket 记 0.0），
    # 因此该计数对所有 ranking key 通用。调用方据此做加权累加，得到严格的
    # per-protein 平均，而不是 mean-of-batch-means（末批不满时两者不等）。
    result[CONTACT_RANKING_SAMPLE_COUNT_KEY] = float(batch_size)

    long_breakdown = breakdown.get("long", breakdown.get("all", {}))
    result["contact_ap"] = float(breakdown.get("all", {}).get("ap", 0.0))
    result["contact_ap_long_range"] = float(long_breakdown.get("ap", 0.0))
    for legacy_suffix in ("p_at_l", "p_at_l2", "p_at_l5", "p_at_l10"):
        if legacy_suffix in long_breakdown:
            result[f"contact_{legacy_suffix}"] = float(long_breakdown[legacy_suffix])

    return result
