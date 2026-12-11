#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
二级结构预测模型训练脚本 v2

架构: ESM2-3B (LoRA) -> Linear 分类头
损失: Focal Loss + Label Smoothing + Class Weights

用法:
    python ss_prediction/train.py --config ss_prediction/configs/esm2_3b_lora.yaml
    python ss_prediction/train.py --config ss_prediction/configs/esm2_3b_lora.yaml --resume ss_prediction/checkpoints/esm2_3b_lora
"""

import os

# Must be set before NumPy/MKL-backed libraries are imported.
if not os.environ.get("MKL_THREADING_LAYER"):
    os.environ["MKL_THREADING_LAYER"] = "GNU"
if not os.environ.get("OPENBLAS_NUM_THREADS"):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import time
import json
import math
import random
import argparse
import hashlib
import socket
import subprocess
import csv
import re
import yaml
import h5py
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ss_prediction.models.turn_multitask import compute_turn_multitask_loss, confusion_metrics, summarize_confusion_matrix, TURN_TYPE_NAMES
from ss_prediction.models.ss_model import (
    SSPredictionModel, FocalLoss, LogitAdjustmentLoss, FocalLogitAdjustmentLoss,
)
from ss_prediction.data.ss_dataset import SSDataset, create_dataloaders, ss_collate_fn
from ss_prediction.check_dssp_annotations import run_checks as run_ss_annotation_checks, is_expected_mapping
from ss_prediction.data.ss_mapping import (
    SS3_LABELS,
    SS8_TO_SS5_GROUPS,
    get_label_names,
    map_ss5_to_ss3_array,
    map_ss8_to_ss3_array,
)
from ss_prediction.contact_eval_utils import (
    CONTACT_RANKING_NON_METRIC_KEYS,
    CONTACT_RANKING_SAMPLE_COUNT_KEY,
    SUPPORTED_CONTACT_LOSS_TYPES,
    accumulate_contact_threshold_counts,
    build_contact_targets_from_coords,
    compute_contact_loss,
    compute_contact_threshold_counts,
    compute_contact_ranking_metrics,
    contact_metric_semantics,
    init_contact_threshold_counts,
    resolve_contact_eval_config,
    summarize_contact_threshold_counts,
)


def map_labels_to_ss3_array(ss_labels: np.ndarray, num_classes: int) -> np.ndarray:
    if num_classes == 8:
        return map_ss8_to_ss3_array(ss_labels)
    if num_classes == 5:
        return map_ss5_to_ss3_array(ss_labels)
    raise ValueError(f"不支持从 Q{num_classes} 映射到 Q3")


def sanitize_metric_prefix(value: str) -> str:
    text = str(value).strip().lower()
    sanitized = []
    for char in text:
        if char.isalnum():
            sanitized.append(char)
        else:
            sanitized.append("_")
    prefix = "".join(sanitized).strip("_")
    return prefix or "external_test"


def normalize_external_group(value: object) -> str:
    key = sanitize_metric_prefix(str(value or "auxiliary"))
    if key in {"main", "legacy", "retired", "auxiliary"}:
        return key
    return "auxiliary"


class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    """线性 warmup + cosine 衰减，按 step 调用。"""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr_ratio: float = 0.01, last_epoch: int = -1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch
        if step < 0:
            return self.base_lrs
        min_lrs = [b * self.min_lr_ratio for b in self.base_lrs]
        if step >= self.total_steps:
            return min_lrs
        if step < self.warmup_steps:
            alpha = step / max(1, self.warmup_steps)
            return [ml + (bl - ml) * alpha for bl, ml in zip(self.base_lrs, min_lrs)]
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cos_decay = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return [ml + (bl - ml) * cos_decay for bl, ml in zip(self.base_lrs, min_lrs)]


class SSTrainer:
    """二级结构预测训练器 v2 — ESM2 LoRA + Focal Loss"""

    def __init__(self, config: dict, device: torch.device):
        if config.get("preflight_only", False):
            raise PermissionError("this configuration is a preflight-only research draft")
        self.config = config
        self.device = device
        self.seed = int(self.config.get("seed", self.config.get("data", {}).get("seed", 42)))
        self._apply_native_config_patches()
        self.attention_contact_cfg = self.config.get("attention_contact", {}) or {}
        self.multi_task_cfg = self.config.get("multi_task", {}) or {}
        self.turn_task_cfg = self.config.get("turn_task", {}) or {}
        self.turn_task_enabled = bool(self.turn_task_cfg.get("enabled", False))
        self.turn_loss_weights = dict(self.turn_task_cfg.get("loss_weights", {}) or {})
        self.turn_loss_weight = float(self.turn_task_cfg.get("loss_weight", 1.0))
        if self.turn_task_enabled and not self.turn_task_cfg.get("sidecar_path"):
            raise ValueError("turn_task.enabled requires turn_task.sidecar_path; refusing unlabeled turn training")
        self.dssp8_aux_enabled = bool(self.turn_task_cfg.get("dssp8_aux_enabled", False))
        self.classic_subtype_enabled = bool(self.turn_task_cfg.get("classic_subtype_enabled", False))
        self.classic_subtype_names = tuple(self.turn_task_cfg.get("classic_subtype_names", ()) or ())
        self.turn_allow_missing_sidecar_ids = bool(self.turn_task_cfg.get("allow_missing_sidecar_ids", False))
        if self.classic_subtype_enabled and (not self.classic_subtype_names or len(set(self.classic_subtype_names)) != len(self.classic_subtype_names)):
            raise ValueError("classic_subtype_enabled requires a non-empty unique frozen classic_subtype_names vocabulary")
        if self.dssp8_aux_enabled and not self.turn_task_cfg.get("dssp8_sidecar_path"):
            raise ValueError("turn_task.dssp8_aux_enabled requires turn_task.dssp8_sidecar_path")
        if self.turn_task_enabled and not bool(self.turn_task_cfg.get("training_authorized", False)):
            raise PermissionError("turn-task training is not authorized; keep the pilot heads in CPU verification until data/split gates pass")
        self.contact_task_enabled = bool(self.attention_contact_cfg.get("enabled", False)) and bool(
            self.multi_task_cfg.get("contact_enabled", False)
        )
        self.ss_task_enabled = bool(self.multi_task_cfg.get("ss_enabled", True))
        self.contact_loss_weight = float(self.multi_task_cfg.get("contact_loss_weight", 1.0))
        self.ss_loss_weight = float(self.multi_task_cfg.get("ss_loss_weight", 1.0))
        self.base_contact_loss_weight = float(self.contact_loss_weight)
        self.base_ss_loss_weight = float(self.ss_loss_weight)
        self.contact_loss_type = str(self.multi_task_cfg.get("loss_type", "bce")).strip().lower()
        self.contact_focal_gamma = float(self.multi_task_cfg.get("focal_gamma", 2.0))
        self.contact_positive_reweight = bool(self.multi_task_cfg.get("positive_class_reweight", True))
        self.contact_distance_bucket_loss_weights = {
            str(name).strip().lower(): float(weight)
            for name, weight in (self.multi_task_cfg.get("distance_bucket_loss_weights", {}) or {}).items()
        }
        if self.contact_loss_type not in SUPPORTED_CONTACT_LOSS_TYPES:
            raise ValueError(
                f"multi_task.loss_type={self.contact_loss_type} 不支持，"
                f"仅支持 {list(SUPPORTED_CONTACT_LOSS_TYPES)}"
            )
        self.contact_threshold_angstrom = float(self.attention_contact_cfg.get("contact_threshold_angstrom", 8.0))
        self.contact_min_seq_sep = int(self.attention_contact_cfg.get("min_seq_sep", 6))
        self.contact_long_range_min_seq_sep = int(self.attention_contact_cfg.get("long_range_min_seq_sep", 24))
        self.contact_require_nonzero_structure = bool(self.attention_contact_cfg.get("require_nonzero_structure", False))
        self.contact_structure_source = str(self.attention_contact_cfg.get("structure_source", "structures_padded"))
        self.contact_probe_only = bool(self.attention_contact_cfg.get("probe_only", False))
        self.forward_only_mode = bool(
            self.contact_task_enabled and self.contact_probe_only and (not self.ss_task_enabled)
        )
        if self.forward_only_mode:
            print(
                "提示: 当前配置为 contact probe-only 且未启用 SS 损失；"
                "训练阶段将仅执行前向统计并保存模型，不执行反向传播。"
            )

        self.contact_eval_cfg = resolve_contact_eval_config(self.config, self.attention_contact_cfg)
        self.selection_metric_v2_cfg = self.config.get("selection_metric_v2", {}) or {}
        self.selection_metric_v2_enabled = bool(self.selection_metric_v2_cfg.get("enabled", False))
        legacy_selection_cfg = self.config.get("selection_metric", {}) or {}
        if (
            not self.selection_metric_v2_enabled
            and self.contact_task_enabled
            and "contact_ap_weight" in legacy_selection_cfg
        ):
            print(
                "警告: selection_metric.contact_ap_weight 使用 v1 语义，权重作用于 "
                "contact_ap_long_range（不是全 pair contact_ap）。建议启用 "
                "selection_metric_v2 并显式配置 contact_score_weights。"
            )
        self.logging_v2_cfg = self.config.get("logging_v2", {}) or {}
        self.logging_v2_enabled = bool(self.logging_v2_cfg.get("enabled", False))
        self.logging_v2_write_run_manifest = bool(self.logging_v2_cfg.get("write_run_manifest", True))
        self.lambda_schedule_cfg = self.config.get("lambda_schedule", {}) or {}
        self.lambda_schedule_enabled = bool(self.lambda_schedule_cfg.get("enabled", False))
        self.gradient_strategy_cfg = self.config.get("gradient_strategy", {}) or {}
        self.gradient_strategy_type = str(self.gradient_strategy_cfg.get("type", "none")).strip().lower()
        self.pcgrad_enabled = self.gradient_strategy_type in {"pcgrad", "pc_grad"}
        self.pcgrad_warned_no_params = False
        self.pcgrad_projection_scope = str(
            self.gradient_strategy_cfg.get("projection_scope", "shared_trainable")
        ).strip().lower()
        self.freeze_contact_head_after_epoch = self.config.get("freeze_contact_head_after_epoch", None)
        self.contact_head_frozen_by_schedule = False
        self.swa_eval_v2_cfg = self.config.get("swa_eval_v2", {}) or {}
        self.swa_eval_v2_enabled = bool(self.swa_eval_v2_cfg.get("enabled", False))
        self.metrics_version = str(
            self.logging_v2_cfg.get(
                "metrics_version",
                "selection_metric_v2" if self.selection_metric_v2_enabled else "selection_metric_v1",
            )
        )

        # 组合指标早停：0.5*acc + 0.3*macro_f1 + 0.2*mean(recall_B, recall_I)
        self.best_selection_score = float("-inf")
        self.best_selection_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_acc_epoch = 0
        self.best_macro_f1 = 0.0
        self.best_macro_f1_epoch = 0
        self.best_ss_score = float("-inf")
        self.best_ss_score_epoch = 0
        self.best_contact_score = float("-inf")
        self.best_contact_score_epoch = 0
        # 兼容旧字段：沿用 best_epoch 指向组合指标最佳轮次
        self.best_epoch = 0
        self.global_step = 0

        self.output_dir = Path(config.get("output_dir", "ss_prediction/checkpoints/esm2_3b_lora"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._build_logging_v2()

        self.grad_accum_steps = config.get("gradient_accumulation_steps", 1)
        self._set_global_seed(self.seed)

        self._build_model()
        self._build_data()
        self._build_optimizer()
        self._build_criterion()
        self._build_anti_forgetting()
        self._build_contact_distillation()
        self._build_swa()

        # 混合精度
        self.use_fp16 = config.get("use_fp16", True) and torch.cuda.is_available()
        if self.pcgrad_enabled and self.use_fp16:
            # PCGrad 只在 fp32 分支接线（train_epoch 的 autocast 分支不调用
            # _build_pcgrad_payload）。历史上 allow_fp16=true 会让投影静默变成
            # no-op，训练看起来正常但 gradient_strategy 实际未生效，因此这里改为显式报错。
            if bool(self.gradient_strategy_cfg.get("allow_fp16", False)):
                raise ValueError(
                    "gradient_strategy.type=pcgrad 与 use_fp16=true 不能同时启用："
                    "PCGrad 的手工梯度替换尚未适配 GradScaler，allow_fp16=true 会使梯度投影"
                    "静默失效。请改为 use_fp16: false，或移除 gradient_strategy.allow_fp16。"
                )
            print("PCGrad: 当前实现使用手工梯度替换，已自动关闭 fp16 以避免 GradScaler 干扰。")
            self.use_fp16 = False
        self.scaler = GradScaler("cuda") if self.use_fp16 else None

        # 日志
        self.log_file = self.output_dir / "training_log.jsonl"

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------

    def _set_global_seed(self, seed: int):
        """全链路随机种子：python / numpy / torch / cuda。"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        reproducibility_cfg = self.config.get("reproducibility", {}) or {}
        deterministic = bool(reproducibility_cfg.get("deterministic", False))
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = deterministic
            torch.backends.cudnn.benchmark = not deterministic
        print(f"随机种子: seed={seed}, cudnn_deterministic={deterministic}")

    def _apply_native_config_patches(self):
        """
        将 AC-v2 配置中的历史预留字段自动映射为当前原生可执行字段。
        目前覆盖:
        - fusion_grid_v2.planned_detach_contact_features -> attention_contact.detach_contact_features
        """
        fusion_cfg = self.config.get("fusion_grid_v2", {}) or {}
        if not isinstance(fusion_cfg, dict):
            return
        if not bool(fusion_cfg.get("enabled", False)):
            return

        attention_cfg = self.config.get("attention_contact", {}) or {}
        if not isinstance(attention_cfg, dict):
            attention_cfg = {}

        if "detach_contact_features" in attention_cfg:
            return

        detach_source = None
        detach_value = None
        if "detach_contact_features" in fusion_cfg:
            detach_source = "fusion_grid_v2.detach_contact_features"
            detach_value = bool(fusion_cfg.get("detach_contact_features"))
        elif "planned_detach_contact_features" in fusion_cfg:
            detach_source = "fusion_grid_v2.planned_detach_contact_features"
            detach_value = bool(fusion_cfg.get("planned_detach_contact_features"))

        if detach_source is None:
            return

        attention_cfg["detach_contact_features"] = detach_value
        self.config["attention_contact"] = attention_cfg
        print(
            "配置迁移: "
            f"{detach_source} -> attention_contact.detach_contact_features={detach_value}"
        )

    def _build_logging_v2(self):
        self.run_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            f"_pid{os.getpid()}"
        )
        self.session_id = 0
        self.parent_run_id = None
        self.resume_checkpoint_path = None
        self.checkpoint_events_file = self.output_dir / "checkpoint_events.jsonl"
        self.run_manifest_file = self.output_dir / "run_manifest.json"
        self.log_file = self.output_dir / "training_log.jsonl"
        self.session_log_file = self.log_file
        self.selection_history_file = self.output_dir / "selection_history.csv"

        if self.logging_v2_enabled and self.run_manifest_file.exists():
            try:
                with open(self.run_manifest_file, "r", encoding="utf-8") as handle:
                    previous_manifest = json.load(handle)
                self.parent_run_id = previous_manifest.get("run_id")
            except Exception:
                self.parent_run_id = None

        if self.logging_v2_enabled and bool(self.logging_v2_cfg.get("split_training_sessions", True)):
            session_root = self.output_dir / "training_sessions"
            session_root.mkdir(parents=True, exist_ok=True)
            existing_sessions = sorted(session_root.glob("session_*.jsonl"))
            self.session_id = len(existing_sessions)
            self.session_log_file = session_root / f"session_{self.session_id:03d}.jsonl"
            self._rewrite_aggregated_training_log()
            self._init_selection_history_file()

        self._write_run_manifest()

    def _rewrite_aggregated_training_log(self):
        if not self.logging_v2_enabled:
            return
        session_root = self.output_dir / "training_sessions"
        if not session_root.exists():
            return
        with open(self.log_file, "w", encoding="utf-8") as out_handle:
            for session_file in sorted(session_root.glob("session_*.jsonl")):
                with open(session_file, "r", encoding="utf-8") as in_handle:
                    for line in in_handle:
                        out_handle.write(line)

    def _config_sha256(self) -> str:
        payload = json.dumps(self.config, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _git_metadata(self) -> Dict[str, object]:
        info: Dict[str, object] = {"git_commit": None, "git_dirty": None}
        try:
            inside_work_tree = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if inside_work_tree.returncode != 0:
                return info

            head_check = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if head_check.returncode != 0:
                return info

            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(PROJECT_ROOT),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            status = subprocess.check_output(
                ["git", "status", "--short"],
                cwd=str(PROJECT_ROOT),
                text=True,
                stderr=subprocess.DEVNULL,
            )
            info["git_commit"] = commit
            info["git_dirty"] = bool(status.strip())
        except Exception:
            pass
        return info

    def _write_run_manifest(self):
        if self.logging_v2_enabled and (not self.logging_v2_write_run_manifest):
            return
        payload = {
            "generated_at": datetime.now().astimezone().isoformat(),
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "session_id": self.session_id,
            "seed": self.seed,
            "output_dir": str(self.output_dir),
            "resume_checkpoint_path": self.resume_checkpoint_path,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "metrics_version": self.metrics_version,
            "logging_v2_enabled": self.logging_v2_enabled,
            "write_run_manifest": self.logging_v2_write_run_manifest,
            "split_training_sessions": bool(self.logging_v2_cfg.get("split_training_sessions", True)),
            "selection_metric_v2_enabled": self.selection_metric_v2_enabled,
            "lambda_schedule_enabled": self.lambda_schedule_enabled,
            "contact_eval_v2_enabled": bool(self.contact_eval_cfg.get("enabled", False)),
            "swa_eval_v2_enabled": self.swa_eval_v2_enabled,
            "split_fingerprints": getattr(self, "split_fingerprints", {}),
            "contact_metric_semantics": contact_metric_semantics(),
            "config_sha256": self._config_sha256(),
            "session_log_file": str(self.session_log_file),
            "training_log_file": str(self.log_file),
            "checkpoint_events_file": str(self.checkpoint_events_file),
            "selection_history_file": str(self.selection_history_file),
            "config": self.config,
        }
        payload.update(self._git_metadata())
        with open(self.run_manifest_file, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    @staticmethod
    def _selection_history_fieldnames() -> list[str]:
        return [
            "epoch",
            "run_id",
            "session_id",
            "global_step",
            "lr",
            "train_loss",
            "train_accuracy",
            "train_contact_loss",
            "val_loss",
            "val_accuracy",
            "val_macro_f1",
            "val_selection_score",
            "val_ss_score",
            "val_contact_score",
            "val_contact_ap_long_range",
            "val_contact_p_at_l",
            "val_contact_medium_p_at_l",
            "val_contact_long_p_at_l",
            "best_selection_score",
            "best_selection_epoch",
            "best_ss_score",
            "best_ss_score_epoch",
            "best_contact_score",
            "best_contact_score_epoch",
        ]

    def _init_selection_history_file(self):
        if not self.logging_v2_enabled:
            return
        if self.selection_history_file.exists():
            return
        fieldnames = self._selection_history_fieldnames()
        with open(self.selection_history_file, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()

    def _append_selection_history(self, row: Dict[str, object]):
        if not self.logging_v2_enabled:
            return
        self._init_selection_history_file()
        fieldnames = self._selection_history_fieldnames()
        payload = dict(row)
        payload["run_id"] = self.run_id
        payload["session_id"] = self.session_id
        with open(self.selection_history_file, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(fieldnames=fieldnames, f=handle, extrasaction="ignore")
            writer.writerow(payload)

    @staticmethod
    def _safe_metric(metrics: Optional[dict], key: str) -> Optional[float]:
        if not metrics:
            return None
        value = metrics.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _coerce_float(value: object, default: float = 0.0) -> float:
        if value is None:
            return float(default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def _evaluate_swa_retention(
        self,
        test_metrics: Optional[dict],
        swa_metrics: Optional[dict],
        external_metrics: Optional[dict] = None,
        swa_external_metrics: Optional[dict] = None,
        external_summary: Optional[dict] = None,
        swa_external_summary: Optional[dict] = None,
        external_comparison_by_dataset: Optional[Dict[str, Dict[str, Optional[float]]]] = None,
    ) -> Optional[Dict[str, object]]:
        if (not self.swa_eval_v2_enabled) or (not swa_metrics):
            return None

        rule_cfg = self.swa_eval_v2_cfg.get("retention_rule", {}) or {}
        min_joint_like_gain = float(rule_cfg.get("min_joint_like_gain", 0.0))
        min_external_macro_f1_gain = float(rule_cfg.get("min_external_macro_f1_gain", 0.0))
        max_contact_score_drop = float(rule_cfg.get("max_contact_score_drop", 1.0))
        max_worst_dataset_drop = float(rule_cfg.get("max_worst_dataset_drop", 1.0))

        test_joint = self._safe_metric(test_metrics, "test_selection_score")
        swa_joint = self._safe_metric(swa_metrics, "test_swa_selection_score")
        delta_joint = None if (test_joint is None or swa_joint is None) else float(swa_joint - test_joint)

        external_macro = None
        swa_external_macro = None
        preferred_group = str(rule_cfg.get("external_priority_group", "main")).strip().lower() or "main"
        if external_summary:
            group_payload = ((external_summary.get("groups") or {}).get(preferred_group) or {}).get("aggregate", {})
            external_macro = self._safe_metric(group_payload, "mean_macro_f1")
            if external_macro is None:
                external_macro = self._safe_metric(external_summary.get("aggregate", {}), "mean_macro_f1")
        if swa_external_summary:
            group_payload = ((swa_external_summary.get("groups") or {}).get(preferred_group) or {}).get("aggregate", {})
            swa_external_macro = self._safe_metric(group_payload, "mean_macro_f1")
            if swa_external_macro is None:
                swa_external_macro = self._safe_metric(swa_external_summary.get("aggregate", {}), "mean_macro_f1")
        if external_macro is None:
            external_macro = self._safe_metric(external_metrics, "external_test_macro_f1")
        if swa_external_macro is None:
            swa_external_macro = self._safe_metric(swa_external_metrics, "external_test_swa_macro_f1")
        delta_external_macro = (
            None
            if (external_macro is None or swa_external_macro is None)
            else float(swa_external_macro - external_macro)
        )

        test_contact = self._safe_metric(test_metrics, "test_contact_score")
        if test_contact is None:
            test_contact = self._safe_metric(test_metrics, "test_contact_ap_long_range")
        swa_contact = self._safe_metric(swa_metrics, "test_swa_contact_score")
        if swa_contact is None:
            swa_contact = self._safe_metric(swa_metrics, "test_swa_contact_ap_long_range")
        contact_drop = (
            None
            if (test_contact is None or swa_contact is None)
            else float(max(0.0, test_contact - swa_contact))
        )

        comparison = self._compare_metric_groups(test_metrics, swa_metrics)
        if external_metrics and swa_external_metrics:
            comparison.update(self._compare_metric_groups(external_metrics, swa_external_metrics))
        for dataset_name, dataset_comparison in (external_comparison_by_dataset or {}).items():
            for metric_name, delta_value in (dataset_comparison or {}).items():
                comparison[f"{dataset_name}.{metric_name}"] = delta_value
        worst_drop = 0.0
        for delta_value in comparison.values():
            if delta_value is None:
                continue
            delta_float = float(delta_value)
            if delta_float < 0:
                worst_drop = max(worst_drop, -delta_float)

        checks = {
            "joint_like_gain_ok": (delta_joint is None) or (delta_joint >= min_joint_like_gain),
            "external_macro_f1_gain_ok": (
                (delta_external_macro is None)
                or (delta_external_macro >= min_external_macro_f1_gain)
            ),
            "contact_score_drop_ok": (contact_drop is None) or (contact_drop <= max_contact_score_drop),
            "worst_dataset_drop_ok": (worst_drop <= max_worst_dataset_drop),
        }
        recommend_swa = all(checks.values())

        return {
            "enabled": True,
            "compare_checkpoints": self.swa_eval_v2_cfg.get("compare_checkpoints", ["best", "swa"]),
            "thresholds": {
                "min_joint_like_gain": min_joint_like_gain,
                "min_external_macro_f1_gain": min_external_macro_f1_gain,
                "max_contact_score_drop": max_contact_score_drop,
                "max_worst_dataset_drop": max_worst_dataset_drop,
                "external_priority_group": preferred_group,
            },
            "observed": {
                "delta_joint_like": delta_joint,
                "delta_external_macro_f1": delta_external_macro,
                "contact_score_drop": contact_drop,
                "worst_dataset_drop": float(worst_drop),
                "comparison_deltas": comparison,
                "external_summary": external_summary,
                "swa_external_summary": swa_external_summary,
            },
            "checks": checks,
            "recommendation": {
                "keep_swa": bool(recommend_swa),
                "preferred_checkpoint": "swa" if recommend_swa else "best",
            },
        }

    def _append_checkpoint_event(self, payload: Dict[str, object]):
        if not self.logging_v2_enabled:
            return
        event = dict(payload)
        event["timestamp"] = datetime.now().astimezone().isoformat()
        event["run_id"] = self.run_id
        event["session_id"] = self.session_id
        with open(self.checkpoint_events_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    @staticmethod
    def _compare_metric_groups(base_metrics: Optional[dict], compare_metrics: Optional[dict]) -> Dict[str, Optional[float]]:
        if not base_metrics or not compare_metrics:
            return {}
        candidate_pairs = [
            ("accuracy", "test_accuracy", "test_swa_accuracy"),
            ("macro_f1", "test_macro_f1", "test_swa_macro_f1"),
            ("contact_ap_long_range", "test_contact_ap_long_range", "test_swa_contact_ap_long_range"),
            ("contact_p_at_l", "test_contact_p_at_l", "test_swa_contact_p_at_l"),
            ("contact_p_at_l10", "test_contact_p_at_l10", "test_swa_contact_p_at_l10"),
            ("contact_true_accuracy", "test_contact_true_accuracy", "test_swa_contact_true_accuracy"),
            ("external_accuracy", "external_test_accuracy", "external_test_swa_accuracy"),
            ("external_macro_f1", "external_test_macro_f1", "external_test_swa_macro_f1"),
            (
                "external_contact_ap_long_range",
                "external_test_contact_ap_long_range",
                "external_test_swa_contact_ap_long_range",
            ),
            ("external_contact_p_at_l", "external_test_contact_p_at_l", "external_test_swa_contact_p_at_l"),
            ("external_contact_p_at_l10", "external_test_contact_p_at_l10", "external_test_swa_contact_p_at_l10"),
            (
                "external_contact_true_accuracy",
                "external_test_contact_true_accuracy",
                "external_test_swa_contact_true_accuracy",
            ),
        ]
        result: Dict[str, Optional[float]] = {}
        for alias, base_key, compare_key in candidate_pairs:
            if base_key in base_metrics and compare_key in compare_metrics:
                result[f"delta_{alias}"] = float(compare_metrics[compare_key]) - float(base_metrics[base_key])
        return result

    @staticmethod
    def _compare_eval_splits(
        base_metrics: Optional[dict],
        compare_metrics: Optional[dict],
        base_split: str,
        compare_split: str,
        alias_prefix: str = "",
    ) -> Dict[str, Optional[float]]:
        if not base_metrics or not compare_metrics:
            return {}
        metric_suffixes = [
            "accuracy",
            "macro_f1",
            "contact_ap_long_range",
            "contact_p_at_l",
            "contact_p_at_l10",
            "contact_true_accuracy",
            "selection_score",
            "ss_score",
            "contact_score",
        ]
        result: Dict[str, Optional[float]] = {}
        for suffix in metric_suffixes:
            base_key = f"{base_split}_{suffix}"
            compare_key = f"{compare_split}_{suffix}"
            if base_key not in base_metrics or compare_key not in compare_metrics:
                continue
            base_value = base_metrics.get(base_key)
            compare_value = compare_metrics.get(compare_key)
            if base_value is None or compare_value is None:
                result[f"delta_{alias_prefix}{suffix}"] = None
                continue
            try:
                result[f"delta_{alias_prefix}{suffix}"] = float(compare_value) - float(base_value)
            except (TypeError, ValueError):
                result[f"delta_{alias_prefix}{suffix}"] = None
        return result

    @staticmethod
    def _metric_value(metrics: Dict[str, object], split_name: str, metric_suffix: str) -> Optional[float]:
        value = metrics.get(f"{split_name}_{metric_suffix}")
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _format_metric(value: object, digits: int = 4, default: float = 0.0) -> str:
        if default is None:
            default = 0.0
        if value is None:
            value = default
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return f"{float(default):.{digits}f}"

    def _print_eval_summary(self, metrics: Dict[str, object], split_name: str, label: str):
        def m(suffix: str, default: float = 0.0, digits: int = 4) -> str:
            return self._format_metric(metrics.get(f"{split_name}_{suffix}", default), digits=digits, default=default)

        print(f"\n{label}结果:")
        if self.ss_task_enabled:
            print(f"  准确率: {m('accuracy')}")
            print(f"  损失: {m('loss')}")
            if f"{split_name}_accuracy_3class" in metrics:
                print(f"  三分类映射准确率: {m('accuracy_3class')}")
                print(f"  三分类映射 Macro-F1: {m('macro_f1_3class')}")
            class_acc = metrics.get(f"{split_name}_class_accuracy", {})
            if class_acc:
                print("  各类准确率:")
                for k, v in class_acc.items():
                    print(f"    {k}: {self._format_metric(v)}")
            if self.contact_task_enabled:
                print(
                    "  Contact:      "
                    f"Acc={m('contact_accuracy')}  "
                    f"TrueAcc={m('contact_true_accuracy')}  "
                    f"True={m('contact_true_pairs', metrics.get(f'{split_name}_contact_pos_pairs', 0.0), digits=0)}  "
                    f"TP={m('contact_true_positive_pairs', digits=0)}  "
                    f"P@L={m('contact_p_at_l')}  "
                    f"AP-LR={m('contact_ap_long_range')}"
                )
        elif self.contact_task_enabled:
            print(f"  Contact 损失: {m('contact_loss')}")
            print(f"  Contact 准确率: {m('contact_accuracy')}")
            print(f"  Contact 真值准确率: {m('contact_true_accuracy')}")
            print(f"  Contact 真实数量: {m('contact_true_pairs', metrics.get(f'{split_name}_contact_pos_pairs', 0.0), digits=0)}")
            print(f"  Contact P@L: {m('contact_p_at_l')}")
            print(f"  Contact AP-LR: {m('contact_ap_long_range')}")
        else:
            print(f"  损失: {m('loss')}")

    def _external_result_payload(
        self,
        config_name: str,
        dataset_name: str,
        dataset_info: Dict[str, object],
        external_metrics: Dict[str, object],
        split_name: str,
        test_metrics: Dict[str, object],
    ) -> Dict[str, object]:
        return {
            "config_name": config_name,
            "dataset_name": dataset_name,
            "display_name": dataset_info.get("display_name", dataset_name),
            "group": dataset_info.get("group", "auxiliary"),
            "data_dir": dataset_info.get("data_dir"),
            "best_selection_score": self.best_selection_score,
            "best_selection_epoch": self.best_selection_epoch,
            "best_val_accuracy": self.best_val_acc,
            "best_val_accuracy_epoch": self.best_val_acc_epoch,
            "best_macro_f1": self.best_macro_f1,
            "best_macro_f1_epoch": self.best_macro_f1_epoch,
            "best_ss_score": self.best_ss_score,
            "best_ss_score_epoch": self.best_ss_score_epoch,
            "best_contact_score": self.best_contact_score,
            "best_contact_score_epoch": self.best_contact_score_epoch,
            "best_epoch": self.best_selection_epoch,
            "external_test_accuracy": self._metric_value(external_metrics, split_name, "accuracy"),
            "external_test_loss": self._metric_value(external_metrics, split_name, "loss"),
            "external_test_macro_f1": self._metric_value(external_metrics, split_name, "macro_f1"),
            "external_test_accuracy_3class": self._metric_value(external_metrics, split_name, "accuracy_3class"),
            "external_test_macro_f1_3class": self._metric_value(external_metrics, split_name, "macro_f1_3class"),
            "external_test_micro_f1_3class": self._metric_value(external_metrics, split_name, "micro_f1_3class"),
            "external_test_class_accuracy": external_metrics.get(f"{split_name}_class_accuracy", {}),
            "external_test_class_accuracy_3class": external_metrics.get(f"{split_name}_class_accuracy_3class", {}),
            "external_test_metrics": external_metrics,
            "test_metrics": test_metrics,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "metrics_version": self.metrics_version,
            "config": self.config,
        }

    def _summarize_external_metrics_by_dataset(
        self,
        metrics_by_dataset: Dict[str, Dict[str, object]],
        dataset_infos: Optional[Dict[str, Dict[str, object]]] = None,
        swa: bool = False,
    ) -> Dict[str, object]:
        per_dataset: Dict[str, Dict[str, Optional[float]]] = {}
        groups: Dict[str, Dict[str, object]] = {}
        macro_values = []
        accuracy_values = []
        contact_score_values = []
        contact_ap_values = []

        def ensure_group(name: str) -> Dict[str, object]:
            key = normalize_external_group(name)
            if key not in groups:
                groups[key] = {
                    "per_dataset": {},
                    "_macro_values": [],
                    "_accuracy_values": [],
                    "_contact_score_values": [],
                    "_contact_ap_values": [],
                }
            return groups[key]

        for idx, (dataset_name, metrics) in enumerate(metrics_by_dataset.items()):
            if swa:
                split_name = "external_test_swa" if idx == 0 else f"external_test_swa_{dataset_name}"
            else:
                split_name = "external_test" if idx == 0 else f"external_test_{dataset_name}"
            dataset_info = (dataset_infos or {}).get(dataset_name, {})
            group_name = normalize_external_group(dataset_info.get("group", "auxiliary"))
            row = {
                "group": group_name,
                "accuracy": self._metric_value(metrics, split_name, "accuracy"),
                "macro_f1": self._metric_value(metrics, split_name, "macro_f1"),
                "selection_score": self._metric_value(metrics, split_name, "selection_score"),
                "ss_score": self._metric_value(metrics, split_name, "ss_score"),
                "contact_score": self._metric_value(metrics, split_name, "contact_score"),
                "contact_p_at_l": self._metric_value(metrics, split_name, "contact_p_at_l"),
                "contact_ap_long_range": self._metric_value(metrics, split_name, "contact_ap_long_range"),
            }
            per_dataset[dataset_name] = row
            group_payload = ensure_group(group_name)
            group_payload["per_dataset"][dataset_name] = row
            if row["macro_f1"] is not None:
                macro_values.append(float(row["macro_f1"]))
                group_payload["_macro_values"].append(float(row["macro_f1"]))
            if row["accuracy"] is not None:
                accuracy_values.append(float(row["accuracy"]))
                group_payload["_accuracy_values"].append(float(row["accuracy"]))
            if row["contact_score"] is not None:
                contact_score_values.append(float(row["contact_score"]))
                group_payload["_contact_score_values"].append(float(row["contact_score"]))
            if row["contact_ap_long_range"] is not None:
                contact_ap_values.append(float(row["contact_ap_long_range"]))
                group_payload["_contact_ap_values"].append(float(row["contact_ap_long_range"]))

        def mean_or_none(values):
            return float(np.mean(values)) if values else None

        group_summaries: Dict[str, Dict[str, object]] = {}
        for group_name, payload in groups.items():
            group_summaries[group_name] = {
                "per_dataset": payload["per_dataset"],
                "aggregate": {
                    "num_datasets": int(len(payload["per_dataset"])),
                    "mean_accuracy": mean_or_none(payload["_accuracy_values"]),
                    "mean_macro_f1": mean_or_none(payload["_macro_values"]),
                    "mean_contact_score": mean_or_none(payload["_contact_score_values"]),
                    "mean_contact_ap_long_range": mean_or_none(payload["_contact_ap_values"]),
                },
            }

        return {
            "per_dataset": per_dataset,
            "aggregate": {
                "num_datasets": int(len(per_dataset)),
                "mean_accuracy": mean_or_none(accuracy_values),
                "mean_macro_f1": mean_or_none(macro_values),
                "mean_contact_score": mean_or_none(contact_score_values),
                "mean_contact_ap_long_range": mean_or_none(contact_ap_values),
            },
            "groups": group_summaries,
        }

    @staticmethod
    def _build_model_from_config(
        model_cfg: dict,
        lora_cfg: dict,
        attention_contact_cfg: Optional[dict] = None,
    ) -> SSPredictionModel:
        return SSPredictionModel(
            esm_model_name=model_cfg.get("esm_model_name", "esm2_t36_3B_UR50D"),
            num_classes=model_cfg.get("num_classes", 8),
            max_length=model_cfg.get("max_length", 1024),
            dropout=model_cfg.get("dropout", 0.1),
            use_lora=lora_cfg.get("enabled", True),
            use_dora=lora_cfg.get("use_dora", False),
            peft_method=lora_cfg.get("peft_method", "lora"),
            lora_r=lora_cfg.get("r", 8),
            lora_alpha=lora_cfg.get("alpha", 16),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            lora_target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
            head_hidden_dim=model_cfg.get("head_hidden_dim", None),
            use_crf=model_cfg.get("use_crf", False),
            smoother_kernel_size=model_cfg.get("smoother_kernel_size", 0),
            smoother_type=model_cfg.get("smoother_type", "conv"),
            bi_ssm_d_model=model_cfg.get("bi_ssm_d_model", 128),
            bi_ssm_d_state=model_cfg.get("bi_ssm_d_state", 16),
            bi_ssm_d_conv=model_cfg.get("bi_ssm_d_conv", 4),
            bi_ssm_expand=model_cfg.get("bi_ssm_expand", 2),
            bi_ssm_dropout=model_cfg.get("bi_ssm_dropout", 0.0),
            bi_lstm_hidden=model_cfg.get("bi_lstm_hidden", 128),
            bi_lstm_dropout=model_cfg.get("bi_lstm_dropout", 0.05),
            ss_head_type=model_cfg.get("ss_head_type", "linear"),
            ss_head_lstm_hidden=model_cfg.get("ss_head_lstm_hidden", 256),
            ss_head_lstm_layers=model_cfg.get("ss_head_lstm_layers", 1),
            ss_head_use_gvp=model_cfg.get("ss_head_use_gvp", True),
            ss_head_gvp_vector_channels=model_cfg.get("ss_head_gvp_vector_channels", 16),
            ss_head_gvp_hidden_dim=model_cfg.get("ss_head_gvp_hidden_dim", None),
            ss_head_gvp_dropout=model_cfg.get("ss_head_gvp_dropout", 0.05),
            ss_head_gvp_kernel_size=model_cfg.get("ss_head_gvp_kernel_size", 5),
            ss_head_mlp_hidden_dim=model_cfg.get("ss_head_mlp_hidden_dim", model_cfg.get("head_hidden_dim", 512)),
            attention_contact=attention_contact_cfg or {},
            turn_task=model_cfg.get("turn_task", {}) or {},
        )

    @staticmethod
    def _load_filtered_state_dict(model: nn.Module, state_dict: dict, strict: bool = False):
        """过滤不匹配 key，避免不同 stage 结构差异导致加载失败。"""
        current = model.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in current and current[k].shape == v.shape}
        missing = [k for k in current.keys() if k not in filtered]
        unexpected = [k for k in state_dict.keys() if k not in filtered]
        current.update(filtered)
        model.load_state_dict(current, strict=False)
        if unexpected:
            print(f"  [load_state] 忽略不匹配参数: {len(unexpected)} 个")
        if strict and missing:
            raise RuntimeError(f"状态字典缺失参数: {missing[:10]} (共 {len(missing)} 个)")

    @staticmethod
    def _get_label_names(num_classes: int):
        return get_label_names(num_classes)

    @staticmethod
    def _weighted_component_score(components: Dict[str, Dict[str, float]]) -> float:
        total_weight = sum(
            float(item.get("weight", 0.0))
            for item in components.values()
            if item.get("value") is not None and float(item.get("weight", 0.0)) > 0
        )
        if total_weight <= 0:
            return 0.0
        total = sum(
            float(item.get("value", 0.0)) * float(item.get("weight", 0.0))
            for item in components.values()
            if item.get("value") is not None and float(item.get("weight", 0.0)) > 0
        )
        return float(total / total_weight)

    @staticmethod
    def _default_contact_score_weights_v2(mode: str = "ranking_v1") -> Dict[str, float]:
        if str(mode).strip().lower() == "contact_true_accuracy":
            return {
                "contact_true_accuracy": 1.0,
            }
        return {
            "long_p_at_l": 0.30,
            "long_p_at_l2": 0.20,
            "long_p_at_l5": 0.10,
            "long_p_at_l10": 0.05,
            "medium_p_at_l": 0.10,
            "medium_p_at_l2": 0.10,
            "ap_long_range": 0.10,
            "ap_medium_range": 0.05,
        }

    def _resolve_contact_score_weights_v2(self) -> Tuple[str, Dict[str, float]]:
        ranking_weights = self._default_contact_score_weights_v2("ranking_v1")
        configured_weights = self.selection_metric_v2_cfg.get("contact_score_weights", ranking_weights) or {}

        raw_mode = self.selection_metric_v2_cfg.get("contact_score_mode", None)
        mode = "" if raw_mode is None else str(raw_mode).strip().lower()

        if mode in {"ranking", "ranking_v1", "p_at_l_ap", "p@l/ap", "topk_ap"}:
            return "ranking_v1", dict(ranking_weights)
        if mode in {"contact_true_accuracy", "true_accuracy", "true_acc"}:
            return "contact_true_accuracy", self._default_contact_score_weights_v2("contact_true_accuracy")
        if mode in {"custom", "weighted"}:
            return "custom", dict(configured_weights)

        if configured_weights == self._default_contact_score_weights_v2("contact_true_accuracy"):
            return "contact_true_accuracy", dict(configured_weights)
        if configured_weights == ranking_weights:
            return "ranking_v1", dict(configured_weights)
        return "custom", dict(configured_weights)

    def _selection_metric_value_v2(
        self,
        metric_name: str,
        eval_metrics: dict,
        split_name: str,
        class_metrics: Dict[str, Dict[str, float]],
    ) -> float:
        name = str(metric_name).strip().lower()
        direct_map = {
            "accuracy": f"{split_name}_accuracy",
            "macro_f1": f"{split_name}_macro_f1",
            "long_p_at_l": f"{split_name}_contact_long_p_at_l",
            "long_p_at_l2": f"{split_name}_contact_long_p_at_l2",
            "long_p_at_l5": f"{split_name}_contact_long_p_at_l5",
            "long_p_at_l10": f"{split_name}_contact_long_p_at_l10",
            "medium_p_at_l": f"{split_name}_contact_medium_p_at_l",
            "medium_p_at_l2": f"{split_name}_contact_medium_p_at_l2",
            "medium_p_at_l5": f"{split_name}_contact_medium_p_at_l5",
            "medium_p_at_l10": f"{split_name}_contact_medium_p_at_l10",
            "short_p_at_l": f"{split_name}_contact_short_p_at_l",
            "short_p_at_l2": f"{split_name}_contact_short_p_at_l2",
            "short_p_at_l5": f"{split_name}_contact_short_p_at_l5",
            "short_p_at_l10": f"{split_name}_contact_short_p_at_l10",
            "all_p_at_l": f"{split_name}_contact_all_p_at_l",
            "all_p_at_l2": f"{split_name}_contact_all_p_at_l2",
            "all_p_at_l5": f"{split_name}_contact_all_p_at_l5",
            "all_p_at_l10": f"{split_name}_contact_all_p_at_l10",
            "ap_long_range": f"{split_name}_contact_ap_long_range",
            "ap_medium_range": f"{split_name}_contact_ap_medium_range",
            "ap_short_range": f"{split_name}_contact_ap_short_range",
            "ap_all": f"{split_name}_contact_ap",
            "contact_true_accuracy": f"{split_name}_contact_true_accuracy",
            "contact_positive_precision": f"{split_name}_contact_positive_precision",
            "contact_positive_recall": f"{split_name}_contact_positive_recall",
            "contact_positive_f1": f"{split_name}_contact_positive_f1",
        }
        if name == "t_hegtc_family_macro_f1":
            value = eval_metrics.get(f"{split_name}_t_hegtc_family_macro_f1")
            if value is None or not math.isfinite(float(value)):
                raise ValueError("CATH family-macro T_HEGTC F1 is undefined for this selection set")
            return float(value)
        if name in direct_map:
            legacy_aliases = {
                "long_p_at_l": f"{split_name}_contact_p_at_l",
                "long_p_at_l2": f"{split_name}_contact_p_at_l2",
                "long_p_at_l5": f"{split_name}_contact_p_at_l5",
                "long_p_at_l10": f"{split_name}_contact_p_at_l10",
                "ap_long_range": f"{split_name}_contact_ap_long_range",
                "ap_all": f"{split_name}_contact_ap",
            }
            key = direct_map[name]
            if key in eval_metrics:
                return self._coerce_float(eval_metrics.get(key, 0.0), 0.0)
            alias = legacy_aliases.get(name)
            if alias is not None:
                return self._coerce_float(eval_metrics.get(alias, 0.0), 0.0)
            return 0.0
        if name.startswith("recall_"):
            label = metric_name.split("_", 1)[1]
            return self._coerce_float(class_metrics.get(label, {}).get("recall", 0.0), 0.0)
        return 0.0

    def _compute_selection_target(self, eval_metrics: dict, split_name: str = "val") -> dict:
        acc = self._coerce_float(eval_metrics.get(f"{split_name}_accuracy", 0.0), 0.0)
        macro_f1 = self._coerce_float(eval_metrics.get(f"{split_name}_macro_f1", 0.0), 0.0)
        class_metrics = eval_metrics.get(f"{split_name}_class_metrics", {}) or {}
        contact_ap = self._coerce_float(
            eval_metrics.get(
                f"{split_name}_contact_ap_long_range",
                eval_metrics.get(f"{split_name}_contact_ap", 0.0),
            ),
            0.0,
        )
        contact_true_accuracy = self._coerce_float(
            eval_metrics.get(f"{split_name}_contact_true_accuracy", 0.0),
            0.0,
        )
        num_classes = int(self.config.get("model", {}).get("num_classes", 8))

        if self.selection_metric_v2_enabled:
            default_ss_weights = (
                {"accuracy": 0.50, "macro_f1": 0.25, "recall_B": 0.125, "recall_I": 0.125}
                if num_classes == 8
                else {"accuracy": 0.50, "macro_f1": 0.25, "recall_G": 0.125, "recall_T": 0.125}
            )
            default_joint_weights = {"ss_score": 0.70, "contact_score": 0.30}
            ss_weights = self.selection_metric_v2_cfg.get("ss_score_weights", default_ss_weights) or {}
            contact_score_mode, contact_weights = self._resolve_contact_score_weights_v2()
            joint_weights = self.selection_metric_v2_cfg.get("joint_score_weights", default_joint_weights) or {}

            ss_components = {}
            recall_values = {}
            for metric_name, weight in ss_weights.items():
                value = self._selection_metric_value_v2(metric_name, eval_metrics, split_name, class_metrics)
                ss_components[str(metric_name)] = {
                    "weight": float(weight),
                    "value": float(value),
                }
                if str(metric_name).startswith("recall_"):
                    recall_label = str(metric_name).split("_", 1)[1]
                    recall_values[recall_label] = float(value)
            contact_components = {}
            for metric_name, weight in contact_weights.items():
                value = self._selection_metric_value_v2(metric_name, eval_metrics, split_name, class_metrics)
                contact_components[str(metric_name)] = {
                    "weight": float(weight),
                    "value": float(value),
                }

            ss_score = self._weighted_component_score(ss_components) if self.ss_task_enabled else 0.0
            contact_score = self._weighted_component_score(contact_components) if self.contact_task_enabled else 0.0
            recall_mean = float(sum(recall_values.values()) / len(recall_values)) if recall_values else 0.0

            if self.ss_task_enabled and self.contact_task_enabled:
                joint_components = {
                    "ss_score": {"weight": float(joint_weights.get("ss_score", 0.70)), "value": ss_score},
                    "contact_score": {"weight": float(joint_weights.get("contact_score", 0.30)), "value": contact_score},
                }
                composite = self._weighted_component_score(joint_components)
            elif self.ss_task_enabled:
                composite = ss_score
            else:
                composite = contact_score

            result = {
                f"{split_name}_selection_score": float(composite),
                f"{split_name}_joint_score": float(composite),
                f"{split_name}_ss_score": float(ss_score),
                f"{split_name}_contact_score": float(contact_score),
                f"{split_name}_selection_recall_mean": float(recall_mean),
                f"{split_name}_selection_contact_ap": float(contact_ap),
                f"{split_name}_selection_contact_true_accuracy": float(contact_true_accuracy),
                f"{split_name}_selection_breakdown": {
                    "ss_components": ss_components,
                    "contact_components": contact_components,
                    "contact_score_mode": contact_score_mode,
                    "joint_weights": {
                        "ss_score": float(joint_weights.get("ss_score", 0.70)),
                        "contact_score": float(joint_weights.get("contact_score", 0.30)),
                    },
                    "ss_score": float(ss_score),
                    "contact_score": float(contact_score),
                    "joint_score": float(composite),
                },
            }
            for label, value in recall_values.items():
                result[f"{split_name}_recall_{label}"] = float(value)
            return result

        sel_cfg = self.config.get("selection_metric", {}) or {}
        if (not self.ss_task_enabled) and self.contact_task_enabled:
            acc_w = 0.0
            macro_w = 0.0
            recall_w = 0.0
            contact_w = float(sel_cfg.get("contact_ap_weight", 1.0))
            recall_labels = []
        else:
            default_acc_w = 0.5 if num_classes == 8 else 0.55
            default_macro_w = 0.3 if num_classes == 8 else 0.45
            default_recall_w = 0.2 if num_classes == 8 else 0.0
            default_recall_labels = ["B", "I"] if num_classes == 8 else []
            default_contact_w = 0.0
            acc_w = float(sel_cfg.get("accuracy_weight", default_acc_w))
            macro_w = float(sel_cfg.get("macro_f1_weight", default_macro_w))
            recall_w = float(sel_cfg.get("class_recall_weight", default_recall_w))
            contact_w = float(sel_cfg.get("contact_ap_weight", default_contact_w))
            recall_labels = [
                str(x).strip() for x in sel_cfg.get("class_recall_labels", default_recall_labels)
                if str(x).strip()
            ]

        recall_values = {
            label: float(class_metrics.get(label, {}).get("recall", 0.0))
            for label in recall_labels
        }
        recall_mean = (
            float(sum(recall_values.values()) / len(recall_values))
            if recall_values and recall_w > 0
            else 0.0
        )
        ss_components = {
            "accuracy": {"weight": float(acc_w), "value": float(acc)},
            "macro_f1": {"weight": float(macro_w), "value": float(macro_f1)},
            "recall_mean": {"weight": float(recall_w), "value": float(recall_mean)},
        }
        contact_components = {
            "ap_long_range": {"weight": float(contact_w), "value": float(contact_ap)}
        }
        ss_score = self._weighted_component_score(ss_components) if self.ss_task_enabled else 0.0
        contact_score = self._weighted_component_score(contact_components) if self.contact_task_enabled else 0.0
        if self.ss_task_enabled and self.contact_task_enabled and contact_w > 0:
            composite = self._weighted_component_score(
                {
                    "ss_score": {"weight": 1.0, "value": ss_score},
                    "contact_score": {"weight": 1.0, "value": contact_score},
                }
            )
        elif self.ss_task_enabled:
            composite = ss_score
        else:
            composite = contact_score

        result = {
            f"{split_name}_selection_score": float(composite),
            f"{split_name}_joint_score": float(composite),
            f"{split_name}_ss_score": float(ss_score),
            f"{split_name}_contact_score": float(contact_score),
            f"{split_name}_selection_recall_mean": float(recall_mean),
            f"{split_name}_selection_contact_ap": float(contact_ap),
            f"{split_name}_selection_contact_true_accuracy": float(contact_true_accuracy),
        }
        for label, value in recall_values.items():
            result[f"{split_name}_recall_{label}"] = float(value)
        return result

    def _resolve_contact_lambda_weight(self, epoch: int, batch_idx: Optional[int] = None) -> float:
        if not self.lambda_schedule_enabled:
            return float(self.base_contact_loss_weight)
        cfg = self.lambda_schedule_cfg
        schedule_type = str(cfg.get("type", cfg.get("schedule_name", "constant"))).strip().lower()
        if schedule_type in {"", "constant"}:
            return float(cfg.get("value", self.base_contact_loss_weight))

        by = str(cfg.get("by", "epoch")).strip().lower()
        if by == "step":
            steps_per_epoch = max(1, math.ceil(len(self.train_loader) / self.grad_accum_steps))
            step_progress = float(self.global_step)
            if batch_idx is not None:
                step_progress += float(batch_idx) / max(1.0, float(self.grad_accum_steps))
            position = step_progress
            start_pos = float(cfg.get("start_step", 0))
            end_pos = float(cfg.get("end_step", max(1, self.config.get("epochs", 1) * steps_per_epoch - 1)))
        else:
            position = float(epoch)
            start_pos = float(cfg.get("start_epoch", 0))
            end_pos = float(cfg.get("end_epoch", max(0, self.config.get("epochs", 1) - 1)))

        if schedule_type == "piecewise":
            points_raw = cfg.get("points", [])
            points = []
            for item in points_raw:
                if isinstance(item, dict):
                    x = float(item.get("position", item.get("epoch", item.get("step", 0))))
                    y = float(item.get("value", item.get("weight", self.base_contact_loss_weight)))
                    points.append((x, y))
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    points.append((float(item[0]), float(item[1])))
            if not points:
                return float(self.base_contact_loss_weight)
            points.sort(key=lambda x: x[0])
            value = float(points[0][1])
            for point_pos, point_value in points:
                if position >= point_pos:
                    value = float(point_value)
                else:
                    break
            return value

        start_weight = float(cfg.get("start", self.base_contact_loss_weight))
        end_weight = float(cfg.get("end", self.base_contact_loss_weight))
        if end_pos <= start_pos:
            return end_weight
        alpha = (position - start_pos) / max(1e-8, (end_pos - start_pos))
        alpha = max(0.0, min(1.0, float(alpha)))
        if schedule_type == "linear":
            return float(start_weight + (end_weight - start_weight) * alpha)
        if schedule_type == "cosine":
            cos_alpha = 0.5 * (1.0 - math.cos(math.pi * alpha))
            return float(start_weight + (end_weight - start_weight) * cos_alpha)
        return float(self.base_contact_loss_weight)

    def _set_loss_weights_for_epoch(self, epoch: int):
        self.contact_loss_weight = float(self._resolve_contact_lambda_weight(epoch))
        self.ss_loss_weight = float(self.base_ss_loss_weight)

    @staticmethod
    def _maybe_remap_pretrained_state_dict(state_dict: dict, model: nn.Module, remap_mode: Optional[str] = None) -> dict:
        mode = str(remap_mode or "").strip().lower()
        if mode not in {"", "none"} and mode != "ss8_to_ss5_hegtc":
            raise ValueError(f"未知 pretrained_label_remap: {remap_mode}")
        if mode in {"", "none"}:
            return state_dict

        current = model.state_dict()
        adapted = dict(state_dict)
        remapped_keys = []
        group_index = [
            torch.tensor(group, dtype=torch.long)
            for group in SS8_TO_SS5_GROUPS
        ]

        for key, value in list(adapted.items()):
            target = current.get(key)
            if target is None:
                continue
            if value.shape == target.shape:
                continue
            if not key.startswith("classifier."):
                continue

            # Final classifier layer: [8, H] -> [5, H] or [8] -> [5]
            if value.ndim >= 1 and value.shape[0] == 8 and target.shape[0] == 5 and value.shape[1:] == target.shape[1:]:
                reduced_rows = []
                for idx in group_index:
                    idx = idx.to(device=value.device)
                    if value.ndim == 1:
                        reduced_rows.append(value.index_select(0, idx).mean(dim=0))
                    else:
                        reduced_rows.append(value.index_select(0, idx).mean(dim=0))
                adapted[key] = torch.stack(reduced_rows, dim=0).to(dtype=value.dtype)
                remapped_keys.append(key)

        if remapped_keys:
            print(f"  [pretrained_remap] 已将以下参数从 SS8 归并到 SS5: {remapped_keys}")
        else:
            print("  [pretrained_remap] 未发现可归并的 SS8->SS5 分类头参数")
        return adapted

    def _build_anti_forgetting(self):
        """
        Stage3 抗遗忘约束:
        - distill_kl: 使用 stage2 teacher logits 做 KL 蒸馏
        - bi_recall_regularizer: 对 B/I token 增加 recall regularizer
        """
        if not self.ss_task_enabled:
            self.anti_forgetting_enabled = False
            self.teacher_model = None
            return

        cfg = self.config.get("anti_forgetting", {}) or {}
        self.anti_forgetting_enabled = bool(cfg.get("enabled", False))
        self.anti_forgetting_method = str(cfg.get("method", "distill_kl")).strip().lower()
        self.anti_forgetting_weight = float(cfg.get("weight", 0.2))
        self.anti_forgetting_temperature = float(cfg.get("temperature", 1.5))
        self.anti_forgetting_bi_classes = cfg.get("bi_classes", [5, 6])
        self.teacher_model = None

        if not self.anti_forgetting_enabled:
            return

        if self.anti_forgetting_method in {"distill", "distill_kl", "teacher_kl", "kl"}:
            teacher_ckpt = cfg.get("teacher_checkpoint") or self.config.get("pretrained_checkpoint")
            if not teacher_ckpt:
                raise ValueError("anti_forgetting.method=distill_kl 需要配置 teacher_checkpoint 或 pretrained_checkpoint")
            teacher_path = Path(teacher_ckpt)
            if not teacher_path.is_absolute():
                teacher_path = PROJECT_ROOT / teacher_path
            if not teacher_path.exists():
                raise FileNotFoundError(f"teacher checkpoint 不存在: {teacher_path}")

            teacher_cfg = cfg.get("teacher_model", {}) or {}
            mc = dict(self.config.get("model", {}))
            lc = dict(self.config.get("lora", {}))
            teacher_lora_cfg = cfg.get("teacher_lora", {}) or {}
            lc.update(teacher_lora_cfg)
            # 默认 teacher 沿用当前结构；可通过 anti_forgetting.teacher_model/teacher_lora 覆盖。
            mc.setdefault("smoother_kernel_size", 0)
            mc.setdefault("smoother_type", "conv")
            mc.setdefault("use_crf", False)
            mc.update(teacher_cfg)
            teacher = self._build_model_from_config(mc, lc, attention_contact_cfg={}).to(self.device)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False

            ckpt = torch.load(teacher_path, map_location=self.device)
            teacher_sd = ckpt.get("model_state_dict", ckpt)
            self._load_filtered_state_dict(teacher, teacher_sd, strict=False)
            self.teacher_model = teacher
            print(
                "抗遗忘: 启用 KL 蒸馏 "
                f"(teacher={teacher_path}, weight={self.anti_forgetting_weight}, T={self.anti_forgetting_temperature})"
            )
        elif self.anti_forgetting_method in {"bi_recall", "bi_recall_regularizer", "recall_regularizer"}:
            print(
                "抗遗忘: 启用 B/I recall regularizer "
                f"(weight={self.anti_forgetting_weight}, bi_classes={self.anti_forgetting_bi_classes})"
            )
        else:
            raise ValueError(f"未知 anti_forgetting.method: {self.anti_forgetting_method}")

    def _compute_anti_forgetting_loss(
        self,
        sequences: list,
        student_logits: torch.Tensor,
        ss_labels_trunc: torch.Tensor,
        mask_trunc: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not self.anti_forgetting_enabled:
            z = student_logits.new_zeros(())
            return z, {}

        valid = (ss_labels_trunc >= 0) & mask_trunc
        if not bool(valid.any()):
            z = student_logits.new_zeros(())
            return z, {}

        method = self.anti_forgetting_method
        if method in {"distill", "distill_kl", "teacher_kl", "kl"}:
            if self.teacher_model is None:
                z = student_logits.new_zeros(())
                return z, {}
            with torch.no_grad():
                teacher_out = self.teacher_model(sequences)
                teacher_logits = teacher_out["ss_logits"]
                min_len = min(teacher_logits.shape[1], student_logits.shape[1])
                teacher_logits = teacher_logits[:, :min_len, :]
            student_logits = student_logits[:, :teacher_logits.shape[1], :]
            valid = valid[:, :teacher_logits.shape[1]]
            t = max(1e-6, self.anti_forgetting_temperature)
            kl = F.kl_div(
                F.log_softmax(student_logits / t, dim=-1),
                F.softmax(teacher_logits / t, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            denom = valid.float().sum().clamp_min(1.0)
            kl_masked = (kl * valid.float()).sum() / denom
            loss = (t * t) * kl_masked * self.anti_forgetting_weight
            return loss, {"anti_forgetting_kl": float(kl_masked.detach().item())}

        # bi_recall_regularizer: 对 B/I 真实 token 的负 log prob 施加额外约束
        num_classes = student_logits.shape[-1]
        target_ids = [int(c) for c in self.anti_forgetting_bi_classes if 0 <= int(c) < num_classes]
        if not target_ids:
            z = student_logits.new_zeros(())
            return z, {}
        bi_mask = torch.zeros_like(valid, dtype=torch.bool)
        for c in target_ids:
            bi_mask |= (ss_labels_trunc == c)
        bi_mask &= valid
        if not bool(bi_mask.any()):
            z = student_logits.new_zeros(())
            return z, {"anti_forgetting_bi_tokens": 0.0}

        log_probs = F.log_softmax(student_logits, dim=-1)
        tgt_logp = log_probs.gather(dim=-1, index=ss_labels_trunc.unsqueeze(-1).clamp_min(0)).squeeze(-1)
        reg = -(tgt_logp[bi_mask]).mean()
        loss = reg * self.anti_forgetting_weight
        return loss, {
            "anti_forgetting_bi_recall_reg": float(reg.detach().item()),
            "anti_forgetting_bi_tokens": float(bi_mask.sum().item()),
        }

    @staticmethod
    def _resolve_path(path_value: object) -> Path:
        path = Path(os.path.expanduser(os.path.expandvars(str(path_value))))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def _build_contact_distillation(self):
        """Pair-level soft contact distillation from a trained contact teacher."""
        cfg = self.config.get("contact_distillation", {}) or {}
        self.contact_distill_enabled = bool(cfg.get("enabled", False))
        self.contact_distill_weight = float(cfg.get("weight", 0.0))
        self.contact_distill_temperature = float(cfg.get("temperature", 1.0))
        self.contact_distill_loss_type = str(cfg.get("loss_type", "soft_bce")).strip().lower()
        self.contact_distill_min_seq_sep = int(cfg.get("min_seq_sep", self.contact_min_seq_sep))
        self.contact_distill_upper_triangle_only = bool(cfg.get("upper_triangle_only", False))
        self.contact_teacher_model = None
        self.contact_distill_warned_no_teacher_logits = False

        if not self.contact_distill_enabled:
            return
        if not self.contact_task_enabled:
            raise ValueError(
                "contact_distillation.enabled=True 需要同时启用 attention_contact.enabled "
                "和 multi_task.contact_enabled"
            )
        if self.contact_distill_loss_type not in {"soft_bce", "bce", "teacher_bce", "mse_prob", "mse"}:
            raise ValueError(
                "contact_distillation.loss_type 仅支持 "
                "['soft_bce', 'bce', 'teacher_bce', 'mse_prob', 'mse']"
            )

        teacher_ckpt = cfg.get("teacher_checkpoint")
        if not teacher_ckpt:
            raise ValueError("contact_distillation.enabled=True 需要配置 teacher_checkpoint")
        teacher_path = self._resolve_path(teacher_ckpt)
        if not teacher_path.exists():
            raise FileNotFoundError(f"contact distillation teacher checkpoint 不存在: {teacher_path}")

        teacher_run_cfg = {}
        teacher_config_path = cfg.get("teacher_config")
        if teacher_config_path:
            resolved_config_path = self._resolve_path(teacher_config_path)
        else:
            resolved_config_path = teacher_path.parent / "config.yaml"
        if resolved_config_path.exists():
            with open(resolved_config_path, "r", encoding="utf-8") as handle:
                teacher_run_cfg = yaml.safe_load(handle) or {}

        use_teacher_config = bool(cfg.get("use_teacher_config", True))
        if use_teacher_config and teacher_run_cfg:
            model_cfg = dict(teacher_run_cfg.get("model", {}) or {})
            lora_cfg = dict(teacher_run_cfg.get("lora", {}) or {})
            attention_cfg = dict(teacher_run_cfg.get("attention_contact", {}) or {})
        else:
            model_cfg = dict(self.config.get("model", {}) or {})
            lora_cfg = dict(self.config.get("lora", {}) or {})
            attention_cfg = dict(self.attention_contact_cfg or {})

        model_cfg.update(cfg.get("teacher_model", {}) or {})
        lora_cfg.update(cfg.get("teacher_lora", {}) or {})
        attention_cfg.update(cfg.get("teacher_attention_contact", {}) or {})
        attention_cfg["enabled"] = True

        teacher = self._build_model_from_config(model_cfg, lora_cfg, attention_contact_cfg=attention_cfg).to(self.device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        ckpt = torch.load(teacher_path, map_location=self.device)
        teacher_sd = ckpt.get("model_state_dict", ckpt)
        self._load_filtered_state_dict(teacher, teacher_sd, strict=False)
        self.contact_teacher_model = teacher
        print(
            "Contact 蒸馏: 启用 soft contact teacher "
            f"(teacher={teacher_path}, weight={self.contact_distill_weight}, "
            f"T={self.contact_distill_temperature}, loss={self.contact_distill_loss_type})"
        )

    def _build_contact_distill_valid_mask(
        self,
        sequences: list,
        target_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        lengths = torch.tensor(
            [min(len(str(seq)), target_len) for seq in sequences],
            dtype=torch.long,
            device=device,
        )
        idx = torch.arange(target_len, device=device)
        node_valid = idx.unsqueeze(0) < lengths.unsqueeze(1)
        seq_sep = (idx.view(1, target_len, 1) - idx.view(1, 1, target_len)).abs()
        valid = node_valid.unsqueeze(2) & node_valid.unsqueeze(1)
        valid = valid & (seq_sep >= max(0, self.contact_distill_min_seq_sep))
        if self.contact_distill_upper_triangle_only:
            valid = valid & (idx.view(1, target_len, 1) < idx.view(1, 1, target_len))
        return valid

    def _compute_contact_distillation_loss(
        self,
        sequences: list,
        student_contact_logits: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not self.contact_distill_enabled:
            z = torch.tensor(0.0, device=self.device)
            return z, {}
        if student_contact_logits is None:
            z = torch.tensor(0.0, device=self.device)
            return z, {"contact_distill_valid_pairs": 0.0}
        if self.contact_teacher_model is None:
            z = student_contact_logits.sum() * 0.0
            return z, {"contact_distill_valid_pairs": 0.0}

        with torch.no_grad():
            teacher_out = self.contact_teacher_model(sequences)
            teacher_logits = teacher_out.get("contact_logits")
        if teacher_logits is None:
            if not self.contact_distill_warned_no_teacher_logits:
                print("警告: contact distillation teacher 未输出 contact_logits，跳过该项损失。")
                self.contact_distill_warned_no_teacher_logits = True
            z = student_contact_logits.sum() * 0.0
            return z, {"contact_distill_valid_pairs": 0.0}

        target_len = min(student_contact_logits.shape[1], teacher_logits.shape[1])
        student = student_contact_logits[:, :target_len, :target_len]
        teacher = teacher_logits[:, :target_len, :target_len].detach()
        valid = self._build_contact_distill_valid_mask(sequences, target_len, student.device)
        finite = torch.isfinite(student) & torch.isfinite(teacher)
        valid = valid & finite
        if not bool(valid.any()):
            z = student.sum() * 0.0
            return z, {"contact_distill_valid_pairs": 0.0}

        t = max(1.0e-6, self.contact_distill_temperature)
        student_v = torch.nan_to_num(student[valid], nan=0.0, posinf=20.0, neginf=-20.0)
        teacher_v = torch.nan_to_num(teacher[valid], nan=0.0, posinf=20.0, neginf=-20.0)
        teacher_probs = torch.sigmoid(teacher_v / t).clamp(1.0e-6, 1.0 - 1.0e-6)

        if self.contact_distill_loss_type in {"mse_prob", "mse"}:
            student_probs = torch.sigmoid(student_v / t)
            raw_loss = F.mse_loss(student_probs, teacher_probs, reduction="mean") * (t * t)
        else:
            raw_loss = F.binary_cross_entropy_with_logits(
                student_v / t,
                teacher_probs,
                reduction="mean",
            ) * (t * t)

        loss = raw_loss * self.contact_distill_weight
        return loss, {
            "contact_distill_loss": float(loss.detach().item()),
            "contact_distill_raw_loss": float(raw_loss.detach().item()),
            "contact_distill_valid_pairs": float(valid.sum().item()),
            "contact_distill_teacher_mean_prob": float(teacher_probs.detach().mean().item()),
        }

    @staticmethod
    def _parse_layer_ranges(value) -> list:
        ranges = []
        if value is None:
            return ranges
        for item in value:
            if isinstance(item, str):
                parts = item.replace(":", "-").split("-")
                if len(parts) != 2:
                    continue
                lo, hi = int(parts[0]), int(parts[1])
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                lo, hi = int(item[0]), int(item[1])
            else:
                continue
            if hi < lo:
                lo, hi = hi, lo
            ranges.append((lo, hi))
        return ranges

    @staticmethod
    def _extract_transformer_layer_index(param_name: str) -> Optional[int]:
        patterns = (
            r"(?:^|\.)(?:layers|layer)\.(\d+)(?:\.|$)",
            r"(?:^|\.)(?:encoder\.layer)\.(\d+)(?:\.|$)",
        )
        for pattern in patterns:
            match = re.search(pattern, param_name)
            if match:
                return int(match.group(1))
        return None

    @staticmethod
    def _is_adapter_param(param_name: str) -> bool:
        lower = param_name.lower()
        return (
            "lora_" in lower
            or "lora." in lower
            or "dora" in lower
            or "magnitude_vector" in lower
        )

    def _apply_lora_layer_freeze(self):
        lc = self.config.get("lora", {}) or {}
        ranges = self._parse_layer_ranges(lc.get("trainable_layer_ranges"))
        if not ranges:
            return
        freeze_non_selected = bool(lc.get("freeze_non_selected_lora_layers", True))
        if not freeze_non_selected:
            return

        selected, frozen, no_layer = 0, 0, 0
        for name, param in self.model.named_parameters():
            if not param.requires_grad or not self._is_adapter_param(name):
                continue
            layer_idx = self._extract_transformer_layer_index(name)
            if layer_idx is None:
                no_layer += 1
                continue
            in_selected = any(lo <= layer_idx <= hi for lo, hi in ranges)
            if in_selected:
                selected += param.numel()
            else:
                param.requires_grad = False
                frozen += param.numel()

        print(
            "LoRA/DoRA layer freeze: "
            f"trainable_ranges={ranges}, selected_params={selected:,}, "
            f"frozen_params={frozen:,}, adapter_params_without_layer={no_layer:,}"
        )

    def _freeze_inactive_turn_heads(self):
        heads = self.model.turn_heads
        weights = self.turn_loss_weights
        tasks = {"presence", "subtype", "classic_subtype", "dssp8_aux", "geometry", "cis", "hbond"}
        if set(weights) != tasks or any(not math.isfinite(float(v)) or float(v) < 0 for v in weights.values()):
            raise ValueError("explicit nonnegative finite weights required for every TURN task")
        active = {name for name in tasks if weights[name] > 0}
        for name in tasks:
            module = getattr(heads, name)
            if module is None and name in active:
                raise ValueError(f"supervised head {name} has not been constructed")
            if module is not None and name not in active:
                module.requires_grad_(False)
        if not active - {"dssp8_aux"}:
            heads.encoder.requires_grad_(False)

    def _apply_epoch_training_strategy(self, epoch: int):
        if self.config.get("adapter_warmup_epochs", 0):
            for parameter in self.warmup_adapters:
                parameter.requires_grad_(epoch >= self.config["adapter_warmup_epochs"])
        if self.freeze_contact_head_after_epoch is None or self.contact_head_frozen_by_schedule:
            return
        try:
            freeze_epoch = int(self.freeze_contact_head_after_epoch)
        except (TypeError, ValueError):
            return
        if epoch < freeze_epoch:
            return
        frozen = 0
        for name, param in self.model.named_parameters():
            if name.startswith("contact_") and param.requires_grad:
                param.requires_grad = False
                frozen += param.numel()
        self.contact_head_frozen_by_schedule = True
        print(
            "训练策略: "
            f"epoch={epoch + 1} 已冻结 contact_* 参数 ({frozen:,} parameters)"
        )

    def _compute_turn_loss(self, outputs: dict, batch: dict) -> torch.Tensor:
        reference = outputs.get("ss_logits")
        if reference is None:
            reference = next(iter(outputs.values()))
        if not self.turn_task_enabled:
            return reference.sum() * 0.0
        required = ("turn_presence_labels", "turn_type_labels", "turn_geometry_targets", "turn_geometry_mask", "turn_hbond_targets", "turn_hbond_mask", "turn_cis_targets", "turn_cis_mask")
        missing = [key for key in required if key not in batch]
        if missing:
            raise RuntimeError(f"turn task enabled but batch lacks audited sidecar targets: {missing}")
        targets = {key: batch[key].to(self.device) for key in required}
        if self.classic_subtype_enabled:
            if "turn_classic_type_labels" not in batch:
                raise RuntimeError("classic subtype task enabled but batch lacks turn_classic_type_labels")
            targets["turn_classic_type_labels"] = batch["turn_classic_type_labels"].to(self.device)
        if self.dssp8_aux_enabled:
            if "dssp8_labels" not in batch:
                raise RuntimeError("DSSP8 auxiliary task enabled but batch lacks dssp8_labels")
            targets["dssp8_labels"] = batch["dssp8_labels"].to(self.device)
        loss, _ = compute_turn_multitask_loss(outputs, targets, self.turn_loss_weights)
        return loss

    def _build_model(self):
        mc = self.config.get("model", {})
        lc = self.config.get("lora", {})

        mc = dict(mc)
        mc["turn_task"] = self.turn_task_cfg
        self.model = self._build_model_from_config(
            mc, lc, attention_contact_cfg=self.attention_contact_cfg
        )
        self.model = self.model.to(self.device)

        if self.config.get("gradient_checkpointing", True):
            self.model.enable_gradient_checkpointing()

        # --- 加载预训练底座权重（用于 CRF / Smoother 微调阶段）---
        pretrained_ckpt = self.config.get("pretrained_checkpoint", None)
        if pretrained_ckpt:
            ckpt_path = Path(pretrained_ckpt)
            if not ckpt_path.is_absolute():
                ckpt_path = PROJECT_ROOT / ckpt_path
            if not ckpt_path.exists():
                raise FileNotFoundError(f"预训练权重不存在: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=self.device)
            state_dict = ckpt.get("model_state_dict", ckpt)
            state_dict = self._maybe_remap_pretrained_state_dict(
                state_dict,
                self.model,
                remap_mode=self.config.get("pretrained_label_remap"),
            )
            # strict=False：新模型可能多了 smoother.* / crf.* 权重，不要求完全匹配
            self._load_filtered_state_dict(self.model, state_dict, strict=False)
            print(f"已加载预训练权重 (strict=False): {ckpt_path}")

        if self.config.get("freeze_non_classifier", False):
            frozen, trainable_classifier = 0, 0
            for name, param in self.model.named_parameters():
                if ("classifier" not in name) and (not name.startswith("ss_head.")):
                    param.requires_grad = False
                    frozen += 1
                else:
                    param.requires_grad = True
                    trainable_classifier += 1
            print(f"已冻结 {frozen} 个参数组，仅训练 SS head/classifier ({trainable_classifier} 个参数组)")

        # --- 冻结所有非 CRF 参数（CRF 微调阶段）---
        if self.config.get("freeze_non_crf", False):
            if not mc.get("use_crf", False):
                raise ValueError("freeze_non_crf=True 但 model.use_crf=False，请检查配置")
            frozen, trainable_crf = 0, 0
            for name, param in self.model.named_parameters():
                if "crf" not in name:
                    param.requires_grad = False
                    frozen += 1
                else:
                    param.requires_grad = True
                    trainable_crf += 1
            print(f"已冻结 {frozen} 个参数组，仅训练 CRF 层 ({trainable_crf} 个参数组)")

        # --- 冻结所有非 Smoother 参数（Smoother 微调阶段）---
        if self.config.get("freeze_non_smoother", False):
            if self.model.smoother is None:
                raise ValueError(
                    "freeze_non_smoother=True 但模型未启用 smoother，请设置 model.smoother_type=bi_lstm 或 model.smoother_kernel_size>0"
                )
            frozen, trainable_smoother = 0, 0
            for name, param in self.model.named_parameters():
                if "smoother" not in name:
                    param.requires_grad = False
                    frozen += 1
                else:
                    param.requires_grad = True
                    trainable_smoother += 1
            print(f"已冻结 {frozen} 个参数组，仅训练 Smoother 层 ({trainable_smoother} 个参数组)")

        # --- 冻结所有非 Contact 参数（Contact head 预热阶段）---
        if self.config.get("freeze_non_contact_head", False):
            if not getattr(self.model, "attention_contact_enabled", False):
                raise ValueError("freeze_non_contact_head=True 但未启用 attention_contact.enabled")
            frozen, trainable_contact = 0, 0
            for name, param in self.model.named_parameters():
                if name.startswith("contact_"):
                    param.requires_grad = True
                    trainable_contact += 1
                else:
                    param.requires_grad = False
                    frozen += 1
            if trainable_contact == 0:
                raise ValueError(
                    "freeze_non_contact_head=True 但未找到可训练的 contact_* 参数；"
                    "请检查是否启用了 probe_only 或 contact 分支配置是否完整"
                )
            print(f"已冻结 {frozen} 个参数组，仅训练 Contact 分支 ({trainable_contact} 个参数组)")

        self._apply_lora_layer_freeze()
        if self.turn_task_cfg.get("freeze_inactive_heads", False):
            self._freeze_inactive_turn_heads()

        total = self.model.get_num_params(trainable_only=False)
        trainable = self.model.get_num_params(trainable_only=True)
        print(f"模型参数: 总计 {total:,} | 可训练 {trainable:,} "
              f"({trainable/total*100:.2f}%)")

    def _build_data(self):
        dc = self.config.get("data", {})
        mc = self.config.get("model", {})

        data_dir = dc.get("data_dir", str(PROJECT_ROOT / "data/processed/cath35_extracted_hdf5_ss"))
        if not Path(data_dir).is_absolute():
            data_dir = str(PROJECT_ROOT / data_dir)
        if not Path(data_dir).exists():
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")
        print(f"数据目录: {data_dir}")
        ss5_mapping = dc.get("ss5_mapping", "hegtc")
        ss3_source = dc.get("ss3_source", "q8_mapped")
        ss3_mapping = dc.get("ss3_mapping", "canonical")
        print(f"SS5 映射: {ss5_mapping}")
        print(f"SS3 策略: source={ss3_source}, mapping={ss3_mapping}")
        print(
            "多任务开关: "
            f"ss_enabled={self.ss_task_enabled}, "
            f"contact_enabled={self.contact_task_enabled}"
        )

        # 解析外部验证集路径
        external_val_dir = dc.get("external_val_dir")
        if external_val_dir and not Path(external_val_dir).is_absolute():
            external_val_dir = str(PROJECT_ROOT / external_val_dir)

        # 解析外部测试集路径
        external_test_dir = dc.get("external_test_dir")
        if external_test_dir and not Path(external_test_dir).is_absolute():
            external_test_dir = str(PROJECT_ROOT / external_test_dir)
        if dc.get("split_manifest") is not None and (external_val_dir or external_test_dir or dc.get("external_test_sets")):
            raise ValueError("use a separate evaluation config for external data with a frozen split manifest")
        self.external_test_specs = self._resolve_external_test_specs(dc, external_test_dir)

        # 读取数据集中记录的映射元数据（如有）
        self._print_dataset_mapping_metadata(data_dir, tag="train_data")
        if external_val_dir:
            self._print_dataset_mapping_metadata(external_val_dir, tag="external_val")
        for spec in self.external_test_specs:
            self._print_dataset_mapping_metadata(spec["data_dir"], tag=f"external_test:{spec['name']}")

        # 训练前门禁：检查标签值范围与映射一致性
        gate_cfg = dc.get("mapping_gate", {}) or {}
        gate_enabled = bool(gate_cfg.get("enabled", True))
        gate_max_samples = int(gate_cfg.get("max_samples", 0))
        gate_check_external = bool(gate_cfg.get("check_external", True))
        gate_strict_expected = bool(gate_cfg.get("strict_expected", True))
        default_expected = "canonical" if mc.get("num_classes", 8) == 3 else "any"
        gate_expected = str(gate_cfg.get("expected_mapping", default_expected))

        train_gate_report = None
        if gate_enabled:
            train_gate_report = self._run_mapping_gate(
                data_dir,
                tag="train_data",
                expected_mapping=gate_expected,
                strict_expected=gate_strict_expected,
                max_samples=gate_max_samples,
            )
            if gate_check_external and external_val_dir:
                self._run_mapping_gate(
                    external_val_dir,
                    tag="external_val",
                    expected_mapping=gate_expected,
                    strict_expected=gate_strict_expected,
                    max_samples=gate_max_samples,
                )
            if gate_check_external:
                for spec in self.external_test_specs:
                    self._run_mapping_gate(
                        spec["data_dir"],
                        tag=f"external_test:{spec['name']}",
                        expected_mapping=gate_expected,
                        strict_expected=gate_strict_expected,
                        max_samples=gate_max_samples,
                    )

        dssp_monitor_cfg = dc.get("dssp_fallback_monitor", {}) or {}
        dssp_monitor_enabled = bool(dssp_monitor_cfg.get("enabled", True))
        dssp_warn_ratio = float(dssp_monitor_cfg.get("warn_ratio", 0.1))
        dssp_hard_fail = bool(dssp_monitor_cfg.get("hard_fail", False))
        default_downweight = 1.0 if dc.get("split_manifest") else 0.35
        downweight_factor = float(dssp_monitor_cfg.get("all_coil_downweight", default_downweight))
        use_persistent_hdf5 = bool(dc.get("hdf5_persistent_handles", True))

        self.train_loader, self.val_loader, self.test_loader, self.external_test_loader = create_dataloaders(
            data_dir=data_dir,
            num_classes=mc.get("num_classes", 8),
            max_length=mc.get("max_length", 1024),
            min_length=dc.get("min_length", 30),
            batch_size=dc.get("batch_size", 4),
            val_ratio=dc.get("val_ratio", 0.1),
            test_ratio=dc.get("test_ratio", 0.05),
            num_workers=dc.get("num_workers", 0),
            seed=dc.get("seed", 42),
            external_val_dir=external_val_dir,
            external_test_dir=None,
            ss5_mapping=ss5_mapping,
            ss3_source=ss3_source,
            ss3_mapping=ss3_mapping,
            all_coil_downweight=downweight_factor,
            use_persistent_hdf5=use_persistent_hdf5,
            load_structures=self.contact_task_enabled,
            structure_source=self.contact_structure_source,
            contact_pair_batch_budget=(
                dc.get("contact_pair_batch_budget") if self.contact_task_enabled else None
            ),
            contact_pair_max_batch_size=(
                dc.get("contact_pair_max_batch_size") if self.contact_task_enabled else None
            ),
            turn_sidecar_path=(self.turn_task_cfg.get("sidecar_path") if self.turn_task_enabled else None),
            dssp8_sidecar_path=(self.turn_task_cfg.get("dssp8_sidecar_path") if self.dssp8_aux_enabled else None),
            classic_subtype_names=(list(self.classic_subtype_names) if self.classic_subtype_enabled else None),
            allow_missing_sidecar_ids=self.turn_allow_missing_sidecar_ids,
            split_manifest=dc.get("split_manifest"),
        )
        self.external_test_loaders = self._build_external_test_loaders(
            specs=self.external_test_specs,
            num_classes=mc.get("num_classes", 8),
            max_length=mc.get("max_length", 1024),
            min_length=dc.get("min_length", 30),
            batch_size=dc.get("batch_size", 4),
            num_workers=dc.get("num_workers", 0),
            seed=dc.get("seed", 42),
            ss5_mapping=ss5_mapping,
            ss3_source=ss3_source,
            ss3_mapping=ss3_mapping,
            use_persistent_hdf5=use_persistent_hdf5,
            load_structures=self.contact_task_enabled,
            structure_source=self.contact_structure_source,
        )
        self.split_fingerprints = {
            "train": self.train_loader.dataset.split_fingerprint(),
            "val": self.val_loader.dataset.split_fingerprint(),
            "test": self.test_loader.dataset.split_fingerprint(),
            "external_tests": {
                name: info["loader"].dataset.split_fingerprint()
                for name, info in self.external_test_loaders.items()
            },
        }
        print(
            "Split fingerprints: "
            + ", ".join(
                f"{name}={fingerprint['index_hash']}"
                for name, fingerprint in self.split_fingerprints.items()
                if name != "external_tests"
            )
        )
        self._write_run_manifest()
        if self.external_test_loaders:
            self.external_test_loader = next(iter(self.external_test_loaders.values()))["loader"]
        if len(self.train_loader.dataset) == 0:
            raise ValueError(f"训练集样本数为 0，请检查数据目录: {data_dir}")
        print(f"数据: train={len(self.train_loader.dataset)}, "
              f"val={len(self.val_loader.dataset)}, "
              f"test={len(self.test_loader.dataset)}")
        if self.external_test_loaders:
            summary = ", ".join(
                f"{item['name']}={len(item['loader'].dataset)}"
                for item in self.external_test_loaders.values()
            )
            print(f"外部测试集: {summary}")

        # DSSP fallback 全 C 比例监控（门禁 + 训练集切分视角）
        split_ratio = float(getattr(self.train_loader.dataset, "all_coil_ratio", 0.0))
        split_count = int(getattr(self.train_loader.dataset, "all_coil_count", 0))
        print(
            "训练集全C监控: "
            f"allC_samples={split_count}, allC_ratio={split_ratio:.4f}, "
            f"sampling_downweight={downweight_factor:.3f}"
        )
        if dssp_monitor_enabled:
            gate_ratio = float((train_gate_report or {}).get("all_coil_ratio", split_ratio))
            if gate_ratio >= dssp_warn_ratio:
                msg = (
                    f"DSSP fallback 全C比例偏高: ratio={gate_ratio:.4f}, "
                    f"warn_ratio={dssp_warn_ratio:.4f}"
                )
                if dssp_hard_fail:
                    raise ValueError(msg)
                print(f"警告: {msg}")

    def _resolve_external_test_specs(self, data_cfg: dict, legacy_external_test_dir: Optional[str]) -> list[Dict[str, str]]:
        specs_raw = data_cfg.get("external_test_sets", None)
        specs: list[Dict[str, str]] = []
        if specs_raw:
            for idx, item in enumerate(specs_raw):
                if isinstance(item, str):
                    name = Path(item).name
                    path_value = item
                    display_name = name
                    group_name = "auxiliary"
                elif isinstance(item, dict):
                    path_value = item.get("data_dir") or item.get("path") or item.get("dir")
                    if not path_value:
                        raise ValueError(f"external_test_sets[{idx}] 缺少 data_dir/path/dir")
                    name = item.get("name") or item.get("id") or Path(str(path_value)).name
                    display_name = item.get("display_name") or name
                    group_name = normalize_external_group(item.get("group", "auxiliary"))
                else:
                    raise ValueError(f"external_test_sets[{idx}] 类型不支持: {type(item)!r}")

                path = Path(str(path_value))
                if not path.is_absolute():
                    path = PROJECT_ROOT / path
                if not path.exists():
                    raise FileNotFoundError(f"外部测试集不存在: {path}")
                spec_name = sanitize_metric_prefix(str(name))
                specs.append(
                    {
                        "name": spec_name,
                        "display_name": str(display_name),
                        "group": str(group_name),
                        "data_dir": str(path),
                    }
                )
        elif legacy_external_test_dir:
            specs.append(
                {
                    "name": "cameo",
                    "display_name": "CAMEO",
                    "group": "auxiliary",
                    "data_dir": str(legacy_external_test_dir),
                }
            )

        deduped: list[Dict[str, str]] = []
        seen: set[str] = set()
        for spec in specs:
            name = spec["name"]
            if name in seen:
                suffix = 2
                base_name = name
                while f"{base_name}_{suffix}" in seen:
                    suffix += 1
                spec = dict(spec)
                spec["name"] = f"{base_name}_{suffix}"
                name = spec["name"]
            seen.add(name)
            deduped.append(spec)
        return deduped

    def _build_external_test_loaders(
        self,
        specs: list[Dict[str, str]],
        num_classes: int,
        max_length: int,
        min_length: int,
        batch_size: int,
        num_workers: int,
        seed: int,
        ss5_mapping: str,
        ss3_source: str,
        ss3_mapping: str,
        use_persistent_hdf5: bool,
        load_structures: bool,
        structure_source: str,
    ) -> Dict[str, Dict[str, object]]:
        loaders: Dict[str, Dict[str, object]] = {}
        for offset, spec in enumerate(specs):
            print(f"使用外部测试集 [{spec['name']}]: {spec['data_dir']}")
            dataset = SSDataset(
                spec["data_dir"], num_classes, max_length, min_length,
                split="train", val_ratio=0.0, test_ratio=0.0, seed=seed,
                ss5_mapping=ss5_mapping,
                ss3_source=ss3_source, ss3_mapping=ss3_mapping,
                use_persistent_hdf5=use_persistent_hdf5,
                load_structures=load_structures,
                structure_source=structure_source,
            )
            generator = torch.Generator()
            generator.manual_seed(int(seed) + 10_000 + int(offset))

            def _seed_worker(worker_id: int, base_seed: int = int(seed) + 10_000 + int(offset)):
                worker_seed = (base_seed + int(worker_id)) % (2**32)
                np.random.seed(worker_seed)
                random.seed(worker_seed)
                torch.manual_seed(worker_seed)

            loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=False,
                collate_fn=ss_collate_fn, num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=_seed_worker,
                generator=generator,
                persistent_workers=bool(num_workers > 0),
            )
            loaders[spec["name"]] = {
                "name": spec["name"],
                "display_name": spec["display_name"],
                "group": spec.get("group", "auxiliary"),
                "data_dir": spec["data_dir"],
                "loader": loader,
            }
        return loaders

    @staticmethod
    def _print_dataset_mapping_metadata(data_dir: str, tag: str = "dataset"):
        data_dir = Path(data_dir)
        const_path = data_dir / "constraints.h5"
        stats_path = data_dir / "stats.json"
        if not const_path.exists():
            print(f"[{tag}] 未找到 constraints.h5，跳过映射元数据读取")
            return
        info = {}
        label_keys = []
        try:
            with h5py.File(const_path, "r") as f:
                label_keys = [
                    key for key in (
                        "ss_labels_8_padded",
                        "ss_labels_5_padded",
                        "ss_labels_3_padded",
                    )
                    if key in f
                ]
                for k in (
                    "ss3_mapping_version",
                    "ss3_mapping_description",
                    "ss3_generated_from",
                    "ss3_rewrite_timestamp",
                ):
                    if k in f.attrs:
                        v = f.attrs[k]
                        if isinstance(v, bytes):
                            v = v.decode("utf-8", errors="replace")
                        info[k] = str(v)
        except Exception as e:
            print(f"[{tag}] 读取 constraints.h5 属性失败: {e}")
        if not info and stats_path.exists():
            try:
                with open(stats_path, "r", encoding="utf-8") as f:
                    s = json.load(f)
                for k in (
                    "ss3_mapping_version",
                    "ss3_mapping_description",
                    "ss3_generated_from",
                    "ss3_rewrite_timestamp",
                ):
                    if k in s:
                        info[k] = str(s[k])
            except Exception as e:
                print(f"[{tag}] 读取 stats.json 失败: {e}")
        if info:
            meta = ", ".join(f"{k}={v}" for k, v in info.items())
            print(f"[{tag}] 映射元数据: {meta}")
        elif "ss_labels_8_padded" in label_keys:
            labels = ", ".join(label_keys)
            print(
                f"[{tag}] 旧版数据集未写入显式映射元数据；"
                f"检测到 {labels}，当前 loader 会按配置从 Q8 标签在线映射。"
            )
        elif label_keys:
            labels = ", ".join(label_keys)
            print(
                f"[{tag}] 旧版数据集未写入显式映射元数据；"
                f"检测到 {labels}，将按数据集中已有标签读取。"
            )
        else:
            print(f"[{tag}] 未找到映射元数据，也未检测到标准 SS 标签 key")

    @staticmethod
    def _run_mapping_gate(
        data_dir: str,
        tag: str,
        expected_mapping: str = "any",
        strict_expected: bool = True,
        max_samples: int = 0,
    ):
        report = run_ss_annotation_checks(data_dir, max_samples=max_samples, verbose=0)
        if not report.get("ok", False):
            raise ValueError(f"[{tag}] 标签检查失败: {report.get('error', 'unknown')}")

        inferred = report.get("inferred_mapping_version", "unknown")
        bad8 = int(report.get("out_of_range_8", 0))
        bad3 = int(report.get("out_of_range_3", 0))
        neither = int(report.get("mapping_match_breakdown", {}).get("neither_match", 0))
        all_coil_ratio = float(report.get("all_coil_ratio", 0.0))
        print(
            f"[{tag}] 标签检查: inferred={inferred}, out_of_range_8={bad8}, "
            f"out_of_range_3={bad3}, neither_match={neither}, "
            f"dssp_fallback_allC_ratio={all_coil_ratio:.4f}"
        )

        if bad8 > 0 or bad3 > 0 or neither > 0:
            raise ValueError(
                f"[{tag}] 标签门禁未通过: out_of_range_8={bad8}, out_of_range_3={bad3}, neither_match={neither}"
            )

        expected_ok = is_expected_mapping(report, expected_mapping)
        if expected_ok:
            print(f"[{tag}] 映射门禁通过: expected_mapping={expected_mapping}")
            return report

        msg = (
            f"[{tag}] 映射门禁不匹配: expected_mapping={expected_mapping}, "
            f"inferred={inferred}, breakdown={report.get('mapping_match_breakdown', {})}"
        )
        if strict_expected:
            raise ValueError(msg)
        print(f"警告: {msg}")
        return report

    def _build_optimizer(self):
        oc = self.config.get("optimizer", {})

        # 参数组: LoRA 参数 vs 分类头 vs CRF vs Smoother
        lora_params = []
        classifier_params = []
        ss_head_params = []
        crf_params = []
        smoother_params = []
        contact_params = []
        turn_params = []
        warmup_epochs = self.config.get("adapter_warmup_epochs", 0)
        if type(warmup_epochs) is not int or warmup_epochs < 0:
            raise ValueError("adapter_warmup_epochs must be a nonnegative integer")
        self.warmup_adapters = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if warmup_epochs and self._is_adapter_param(name):
                self.warmup_adapters.append(param)
            if name.startswith("turn_heads.") and "turn_head_lr" in oc:
                turn_params.append(param)
            elif name.startswith("contact_"):
                contact_params.append(param)
            elif name.startswith("ss_head."):
                ss_head_params.append(param)
            elif "smoother" in name:
                smoother_params.append(param)
            elif "crf" in name:
                crf_params.append(param)
            elif "classifier" in name:
                classifier_params.append(param)
            else:
                lora_params.append(param)

        if warmup_epochs and not self.warmup_adapters:
            raise ValueError("adapter warmup requires trainable LoRA/DoRA parameters")
        lora_lr = oc.get("lr", 2e-4)
        classifier_lr = oc.get("classifier_lr", lora_lr * 5)
        # CRF 转移矩阵从随机初始化起步，需要较大 lr（默认与 classifier_lr 一致）
        crf_lr = float(oc.get("crf_lr", classifier_lr))
        # Smoother 从零初始化起步，使用独立 lr（默认与 classifier_lr 一致）
        smoother_lr = float(oc.get("smoother_lr", classifier_lr))
        # Contact 分支独立学习率（默认与 classifier_lr 一致）
        contact_lr = float(oc.get("contact_head_lr", classifier_lr))
        weight_decay = oc.get("weight_decay", 0.01)
        betas = tuple(oc.get("betas", [0.9, 0.999]))

        param_groups = [
            {"params": lora_params, "lr": lora_lr, "name": "lora"},
            {"params": classifier_params, "lr": classifier_lr, "name": "classifier"},
            {"params": ss_head_params, "lr": float(oc.get("ss_head_lr", classifier_lr)), "name": "ss_head"},
            {"params": crf_params, "lr": crf_lr, "name": "crf"},
            {"params": smoother_params, "lr": smoother_lr, "name": "smoother"},
            {"params": contact_params, "lr": contact_lr, "name": "contact"},
            {"params": turn_params, "lr": float(oc.get("turn_head_lr", lora_lr)), "name": "turn_head"},
        ]
        # 过滤空组
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        if not param_groups:
            raise ValueError("无可训练参数（param_groups 为空），请检查冻结策略与模型配置")

        opt_type = oc.get("type", "AdamW")
        if opt_type == "Adam":
            self.optimizer = optim.Adam(param_groups, betas=betas, weight_decay=weight_decay)
        else:
            self.optimizer = optim.AdamW(param_groups, betas=betas, weight_decay=weight_decay)

        # 学习率调度器
        sc = self.config.get("scheduler", {})
        epochs = self.config.get("epochs", 30)
        # 训练循环会在每个 epoch 末处理剩余梯度（不足一个 accum 周期也会 step），
        # 因此这里必须向上取整，保证 total_steps 与真实 scheduler.step 次数一致。
        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / self.grad_accum_steps))
        total_steps = steps_per_epoch * epochs

        warmup_ratio = sc.get("warmup_ratio", 0.1)
        warmup_steps = int(sc.get("warmup_steps", total_steps * warmup_ratio))
        min_lr_ratio = float(sc.get("min_lr_ratio", 0.01))

        scheduler_type = sc.get("type", "cosine_warmup")
        if scheduler_type == "cosine_warmup":
            self.scheduler = CosineWarmupScheduler(
                self.optimizer,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
            )
        elif scheduler_type == "cosine":
            lrs = [g["lr"] for g in param_groups]
            self.scheduler = optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=lrs,
                total_steps=total_steps,
                pct_start=warmup_steps / max(1, total_steps),
                anneal_strategy="cos",
                div_factor=float(sc.get("div_factor", 25.0)),
                final_div_factor=float(sc.get("final_div_factor", 1e4)),
            )
        elif scheduler_type == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max",
                factor=float(sc.get("factor", 0.5)),
                patience=int(sc.get("patience", 5)),
                min_lr=float(sc.get("min_lr", 1e-7)),
            )
        else:
            self.scheduler = None

        group_info = ", ".join(f"{g['name']} lr={g['lr']:.1e}" for g in param_groups)
        print(f"优化器: {opt_type} [{group_info}], "
              f"Scheduler={scheduler_type}, Warmup={warmup_steps} steps")

    def _step_scheduler(self):
        """按 batch 更新调度器，避免 OneCycleLR 在末尾越界。"""
        if self.scheduler is None or isinstance(
            self.scheduler, optim.lr_scheduler.ReduceLROnPlateau
        ):
            return

        # OneCycleLR 对 step 次数有严格上限；恢复训练/数据长度微调时做保护。
        if isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
            total_steps = getattr(self.scheduler, "total_steps", None)
            next_step = getattr(self.scheduler, "last_epoch", -1) + 1
            if total_steps is not None and next_step >= total_steps:
                return

        self.scheduler.step()

    def _build_criterion(self):
        """
        构建损失函数: Focal / CE / LogitAdj / FocalLogitAdj
        支持多种 class weight 策略 + label smoothing

        loss.type:
          - "focal"           : Focal Loss（默认）
          - "ce"              : CrossEntropyLoss
          - "logit_adj"       : Logit Adjustment Loss (Menon et al. 2021)
          - "focal_logit_adj" : Focal + Logit Adjustment 组合

        class_weight 模式（仅 focal / ce 使用）:
          - null           : 无权重
          - "sqrt_inverse" : 1/sqrt(count), 温和惩罚
          - "inverse"      : 1/count, 强惩罚
          - "effective_number" : Cui et al. 2019, 1/(1-beta^n)/(1-beta)
          - "custom"       : 从 loss.custom_weights 读取用户手动指定的列表
        """
        loss_cfg = self.config.get("loss", {})
        loss_type = loss_cfg.get("type", "focal")
        gamma = float(loss_cfg.get("focal_gamma", 0.5))
        label_smoothing = float(loss_cfg.get("label_smoothing", 0.05))
        class_weight_mode = loss_cfg.get("class_weight", None)

        num_classes = self.config.get("model", {}).get("num_classes", 8)
        weight_tensor = None

        # Logit Adjustment 系列需要类别频次
        need_class_freq = loss_type in ("logit_adj", "focal_logit_adj")
        class_freq = None

        if (class_weight_mode or need_class_freq) and self.train_loader is not None:
            if class_weight_mode == "custom" and not need_class_freq:
                custom_w = loss_cfg.get("custom_weights", None)
                if custom_w is None or len(custom_w) != num_classes:
                    raise ValueError(
                        f"class_weight='custom' 需要 loss.custom_weights 列表, "
                        f"长度 = {num_classes}, 得到: {custom_w}"
                    )
                weights = np.array(custom_w, dtype=np.float64)
                weights = weights / weights.sum() * num_classes
                print(f"类别权重 (custom, 归一化后): {weights.round(3).tolist()}")
                weight_tensor = torch.tensor(weights, dtype=torch.float32)
            else:
                counts = self._compute_class_counts_from_dataset(self.train_loader.dataset, num_classes)
                print(f"各类数量: {counts.tolist()}")

                if need_class_freq:
                    class_freq = torch.tensor(counts, dtype=torch.float32)

                if class_weight_mode and class_weight_mode != "custom":
                    if class_weight_mode == "inverse":
                        weights = 1.0 / (counts.astype(np.float64) + 1e-6)
                    elif class_weight_mode == "effective_number":
                        beta = float(loss_cfg.get("effective_number_beta", 0.9999))
                        effective_num = (1.0 - np.power(beta, counts.astype(np.float64))) / (1.0 - beta)
                        weights = 1.0 / (effective_num + 1e-6)
                        print(f"Effective Number (beta={beta}): {effective_num.round(1).tolist()}")
                    else:
                        weights = 1.0 / (np.sqrt(counts.astype(np.float64)) + 1e-6)

                    weights = weights / weights.sum() * num_classes
                    print(f"类别权重 ({class_weight_mode}): {weights.round(3).tolist()}")
                    weight_tensor = torch.tensor(weights, dtype=torch.float32)

                if class_weight_mode == "custom" and need_class_freq:
                    custom_w = loss_cfg.get("custom_weights", None)
                    if custom_w is not None and len(custom_w) == num_classes:
                        cw = np.array(custom_w, dtype=np.float64)
                        cw = cw / cw.sum() * num_classes
                        weight_tensor = torch.tensor(cw, dtype=torch.float32)
                        print(f"类别权重 (custom, 归一化后): {cw.round(3).tolist()}")

        tau = float(loss_cfg.get("tau", 0.3))
        default_range_policy = "clamp" if loss_type in ("logit_adj", "focal_logit_adj") else "warn"
        range_policy = str(loss_cfg.get("range_policy", default_range_policy)).strip().lower()
        rec_tau_max = float(loss_cfg.get("recommended_tau_max", 0.5))
        rec_gamma_min = float(loss_cfg.get("recommended_gamma_min", 0.3))
        rec_gamma_max = float(loss_cfg.get("recommended_gamma_max", 0.5))

        def _handle_out_of_range(param_name: str, value: float, low: Optional[float], high: Optional[float]) -> float:
            low_ok = (low is None) or (value >= low)
            high_ok = (high is None) or (value <= high)
            if low_ok and high_ok:
                return value
            msg = (
                f"loss.{param_name}={value} 超出推荐区间 "
                f"[{low if low is not None else '-inf'}, {high if high is not None else 'inf'}]"
            )
            if range_policy == "error":
                raise ValueError(msg)
            if range_policy == "clamp":
                clipped = value
                if low is not None:
                    clipped = max(clipped, low)
                if high is not None:
                    clipped = min(clipped, high)
                print(f"警告: {msg}，已自动裁剪为 {clipped}")
                return float(clipped)
            print(f"警告: {msg}")
            return value

        if loss_type in ("logit_adj", "focal_logit_adj"):
            tau = _handle_out_of_range("tau", tau, 0.0, rec_tau_max)
        if loss_type in ("focal", "focal_logit_adj"):
            gamma = _handle_out_of_range("focal_gamma", gamma, rec_gamma_min, rec_gamma_max)
        if loss_type == "focal_logit_adj" and (tau > 0.5 or gamma > 0.5):
            print(
                "警告: focal_logit_adj 高 tau/高 gamma 组合存在崩塌风险，"
                "建议使用 tau<=0.5 且 gamma 在 0.3~0.5。"
            )

        if loss_type == "logit_adj":
            if class_freq is None:
                raise ValueError("logit_adj 需要从训练集统计类别频次，请确保 train_loader 可用")
            self.criterion = LogitAdjustmentLoss(
                class_freq=class_freq,
                tau=tau,
                label_smoothing=label_smoothing,
                ignore_index=-1,
            )
            prior_str = (class_freq / class_freq.sum()).numpy().round(4).tolist()
            print(f"损失函数: LogitAdjustmentLoss(tau={tau}, "
                  f"label_smoothing={label_smoothing})")
            print(f"  类别先验 π: {prior_str}")
        elif loss_type == "focal_logit_adj":
            if class_freq is None:
                raise ValueError("focal_logit_adj 需要从训练集统计类别频次")
            self.criterion = FocalLogitAdjustmentLoss(
                class_freq=class_freq,
                tau=tau,
                gamma=gamma,
                label_smoothing=label_smoothing,
                ignore_index=-1,
            )
            prior_str = (class_freq / class_freq.sum()).numpy().round(4).tolist()
            print(f"损失函数: FocalLogitAdjustmentLoss(tau={tau}, gamma={gamma}, "
                  f"label_smoothing={label_smoothing})")
            print(f"  类别先验 π: {prior_str}")
        elif loss_type == "focal":
            self.criterion = FocalLoss(
                gamma=gamma,
                label_smoothing=label_smoothing,
                weight=weight_tensor,
                ignore_index=-1,
            )
            print(f"损失函数: FocalLoss(gamma={gamma}, "
                  f"label_smoothing={label_smoothing})")
        else:
            self.criterion = nn.CrossEntropyLoss(
                ignore_index=-1,
                weight=weight_tensor,
                label_smoothing=label_smoothing,
            )
            print(f"损失函数: CrossEntropyLoss(label_smoothing={label_smoothing})")

        # Class-weight tensors are registered buffers and must follow the training device.
        self.criterion = self.criterion.to(self.device)

    def _build_swa(self):
        sc = self.config.get("swa", {})
        self.swa_enabled = bool(sc.get("enabled", False))
        self.swa_model = None
        self.swa_start = int(sc.get("start_epoch", 0))
        self.swa_freq = int(sc.get("update_freq", 1))
        self.swa_update_bn = bool(sc.get("update_bn", True))
        self.swa_num_updates = 0

        if self.swa_enabled:
            if self.swa_start < 1:
                self.swa_start = 1
            if self.swa_freq < 1:
                self.swa_freq = 1
            self.swa_model = AveragedModel(self.model)
            print(
                f"SWA 已启用: start_epoch={self.swa_start}, "
                f"update_freq={self.swa_freq}, update_bn={self.swa_update_bn}"
            )

    @staticmethod
    def _has_batchnorm(model: nn.Module) -> bool:
        return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())

    @torch.no_grad()
    def _refresh_swa_batchnorm(self):
        if self.swa_model is None:
            return
        swa_module = self.swa_model.module
        if not self._has_batchnorm(swa_module):
            print("SWA 模型未检测到 BatchNorm，跳过统计更新")
            return
        print("更新 SWA BatchNorm 统计...")
        swa_module.train()
        for module in swa_module.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.reset_running_stats()
                module.momentum = None
        for batch in tqdm(self.train_loader, desc="SWA BN", leave=False, dynamic_ncols=True):
            sequences = batch["sequences"]
            swa_module(sequences)

    @staticmethod
    def _compute_class_counts(loader, num_classes: int) -> np.ndarray:
        counts = np.zeros(num_classes, dtype=np.int64)
        for batch in tqdm(loader, desc="统计类别分布", leave=False, dynamic_ncols=True):
            labels = batch["ss_labels"]
            for c in range(num_classes):
                counts[c] += ((labels >= 0) & (labels == c)).sum().item()
        return counts

    @staticmethod
    def _compute_class_counts_from_dataset(dataset, num_classes: int) -> np.ndarray:
        """基于完整 dataset 统计类别频次，避免 drop_last 导致偏差。"""
        if hasattr(dataset, "compute_class_counts"):
            return dataset.compute_class_counts(num_classes)

        counts = np.zeros(num_classes, dtype=np.int64)
        for i in tqdm(range(len(dataset)), desc="统计类别分布(全量dataset)", leave=False, dynamic_ncols=True):
            sample = dataset[i]
            labels = np.asarray(sample["ss_labels"], dtype=np.int64)
            valid = labels[(labels >= 0) & (labels < num_classes)]
            if valid.size == 0:
                continue
            binc = np.bincount(valid, minlength=num_classes)
            counts += binc[:num_classes]
        return counts

    # ------------------------------------------------------------------
    # 损失计算（CRF 或 CE/Focal）
    # ------------------------------------------------------------------

    def _add_transition_constraint(
        self,
        base_loss: torch.Tensor,
        ss_logits: torch.Tensor,
        ss_labels_trunc: torch.Tensor,
        mask_trunc: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize disagreement between predicted and observed adjacent transitions."""
        weight = float(self.config.get("loss", {}).get("transition_loss_weight", 0.0))
        if weight <= 0 or ss_logits.shape[1] < 2:
            return base_loss
        valid = (
            mask_trunc[:, 1:]
            & mask_trunc[:, :-1]
            & (ss_labels_trunc[:, 1:] >= 0)
            & (ss_labels_trunc[:, :-1] >= 0)
        )
        if not bool(valid.any()):
            return base_loss
        probabilities = torch.softmax(ss_logits, dim=-1)
        predicted_transition = 1.0 - (
            probabilities[:, 1:, :] * probabilities[:, :-1, :]
        ).sum(dim=-1)
        target_transition = (
            ss_labels_trunc[:, 1:] != ss_labels_trunc[:, :-1]
        ).to(dtype=predicted_transition.dtype)
        transition_logits = torch.logit(
            predicted_transition.clamp(1e-6, 1.0 - 1e-6)
        )
        transition_loss = F.binary_cross_entropy_with_logits(
            transition_logits[valid],
            target_transition[valid],
        )
        return base_loss + weight * transition_loss

    def _compute_loss(
        self,
        ss_logits: torch.Tensor,
        ss_labels_trunc: torch.Tensor,
        mask_trunc: torch.Tensor,
        model: nn.Module = None,
    ) -> torch.Tensor:
        """
        统一计算损失。
        - use_crf=True : 调用 CRF NLL（负对数似然），mask 屏蔽 padding 和 ignore_index=-1
        - use_crf=False: 调用 self.criterion（Focal/CE），ignore_index=-1 自动处理
        """
        use_crf = self.config.get("model", {}).get("use_crf", False)
        active_model = model if model is not None else self.model
        if use_crf:
            # torchcrf 的 mask 必须从每条序列的第一个时间步开始连续为 True。
            # 数据集允许 -1 表示未标注残基，它可出现在首位或中间，因此将每条
            # 序列拆为连续已标注片段，避免把 ignore 标签误送入 CRF。
            valid = ((ss_labels_trunc >= 0) & mask_trunc).bool()
            total_nll = ss_logits.sum() * 0.0
            total_tokens = 0
            for batch_idx in range(valid.shape[0]):
                positions = torch.nonzero(valid[batch_idx], as_tuple=False).flatten()
                if positions.numel() == 0:
                    continue
                split_at = torch.nonzero(
                    positions[1:] != positions[:-1] + 1, as_tuple=False
                ).flatten() + 1
                for run in torch.tensor_split(positions, split_at.tolist()):
                    start, end = int(run[0]), int(run[-1]) + 1
                    emissions = ss_logits[batch_idx : batch_idx + 1, start:end, :]
                    tags = ss_labels_trunc[batch_idx : batch_idx + 1, start:end]
                    run_mask = torch.ones_like(tags, dtype=torch.bool)
                    total_nll = total_nll - active_model.crf(
                        emissions, tags, mask=run_mask, reduction="sum"
                    )
                    total_tokens += int(run.numel())
            crf_loss = total_nll / max(total_tokens, 1)
            aux_weight = float(self.config.get("loss", {}).get("crf_aux_loss_weight", 0.0))
            if aux_weight <= 0:
                return self._add_transition_constraint(crf_loss, ss_logits, ss_labels_trunc, mask_trunc)
            aux_loss = self.criterion(
                ss_logits.float().reshape(-1, ss_logits.shape[-1]),
                ss_labels_trunc.reshape(-1),
            )
            return self._add_transition_constraint(
                crf_loss + aux_weight * aux_loss, ss_logits, ss_labels_trunc, mask_trunc
            )
        else:
            base_loss = self.criterion(
                ss_logits.float().reshape(-1, ss_logits.shape[-1]),
                ss_labels_trunc.reshape(-1),
            )
            return self._add_transition_constraint(base_loss, ss_logits, ss_labels_trunc, mask_trunc)

    def _build_contact_targets(
        self,
        structure_coords: Optional[torch.Tensor],
        target_len: int,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        if structure_coords is None:
            return None, None, None
        if structure_coords.ndim != 3 or structure_coords.shape[-1] != 3:
            return None, None, None
        coords = structure_coords[:, :target_len, :].to(self.device)
        return build_contact_targets_from_coords(
            coords=coords,
            threshold=self.contact_threshold_angstrom,
            min_seq_sep=self.contact_min_seq_sep,
            require_nonzero=self.contact_require_nonzero_structure,
            range_buckets=self.contact_eval_cfg.get("range_buckets"),
        )

    def _compute_contact_loss(
        self,
        contact_logits: Optional[torch.Tensor],
        contact_targets: Optional[torch.Tensor],
        range_bucket_masks: Optional[Dict[str, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        return compute_contact_loss(
            contact_logits=contact_logits,
            contact_targets=contact_targets,
            loss_type=self.contact_loss_type,
            focal_gamma=self.contact_focal_gamma,
            positive_class_reweight=self.contact_positive_reweight,
            range_bucket_masks=range_bucket_masks,
            distance_bucket_loss_weights=self.contact_distance_bucket_loss_weights,
            device=self.device,
        )

    @staticmethod
    def _average_precision_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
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

    def _compute_contact_ranking_metrics(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        range_bucket_masks: Optional[Dict[str, torch.Tensor]],
        lengths: Optional[torch.Tensor],
    ) -> Dict[str, float]:
        metrics = compute_contact_ranking_metrics(
            probs=probs,
            targets=targets,
            valid_mask=valid_mask,
            lengths=lengths,
            range_bucket_masks=range_bucket_masks,
            topk_specs=self.contact_eval_cfg.get("topk_specs"),
        )
        return {k: v for k, v in metrics.items() if k != "contact_eval_breakdown"}

    def _resolve_length_bins(self):
        ec = self.config.get("evaluation", {}) or {}
        bins = ec.get("length_bins", None)
        if bins is None:
            return [(0, 128), (129, 256), (257, 512), (513, 10**9)]
        parsed = []
        for item in bins:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                lo, hi = int(item[0]), int(item[1])
                parsed.append((lo, hi))
        return parsed or [(0, 128), (129, 256), (257, 512), (513, 10**9)]

    @staticmethod
    def _length_bucket_name(length: int, bins):
        for lo, hi in bins:
            if lo <= length <= hi:
                if hi >= 10**9:
                    return f"{lo}+"
                return f"{lo}-{hi}"
        return "unknown"

    @staticmethod
    def _init_group_stats(num_classes: int):
        return {
            "total": 0,
            "correct": 0,
            "class_tp": np.zeros(num_classes, dtype=np.float64),
            "class_pred": np.zeros(num_classes, dtype=np.float64),
            "class_true": np.zeros(num_classes, dtype=np.float64),
        }

    @staticmethod
    def _accumulate_group_stats(group: dict, true_arr: np.ndarray, pred_arr: np.ndarray, num_classes: int):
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

    @staticmethod
    def _family_t_f1(family_stats, t_index):
        values = []
        for group in family_stats.values():
            denominator = group["class_true"][t_index] + group["class_pred"][t_index]
            if denominator:
                values.append(2.0 * group["class_tp"][t_index] / denominator)
        return (float(np.mean(values)) if values else None), len(values), len(family_stats) - len(values)

    @staticmethod
    def _summarize_group_stats(group: dict, labels: list) -> dict:
        total = float(group["total"])
        if total <= 0:
            return {}
        class_tp = group["class_tp"]
        class_pred = group["class_pred"]
        class_true = group["class_true"]

        valid_precisions = []
        valid_recalls = []
        class_metrics = {}
        for idx, label in enumerate(labels):
            tp = class_tp[idx]
            pred_c = class_pred[idx]
            true_c = class_true[idx]
            precision = tp / pred_c if pred_c > 0 else 0.0
            recall = tp / true_c if true_c > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            class_metrics[label] = {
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

    def _pcgrad_param_allowed(self, name: str) -> bool:
        scope = self.pcgrad_projection_scope
        if scope in {"dora", "dora_shared", "adapter", "adapters"}:
            return self._is_adapter_param(name)
        if scope in {"all", "all_trainable"}:
            return True
        if scope in {"feedback", "feedback_and_dora"}:
            if self._is_adapter_param(name):
                return True
            if name.startswith("contact_"):
                return bool(self.attention_contact_cfg.get("fusion_to_ss", False)) and not bool(
                    self.attention_contact_cfg.get("detach_contact_features", False)
                )
            return False

        if name.startswith("ss_head.") or name.startswith("classifier") or "crf" in name or "smoother" in name:
            return False
        if name.startswith("contact_"):
            return bool(self.attention_contact_cfg.get("fusion_to_ss", False)) and not bool(
                self.attention_contact_cfg.get("detach_contact_features", False)
            )
        return True

    def _get_pcgrad_named_params(self):
        return [
            (name, param)
            for name, param in self.model.named_parameters()
            if param.requires_grad and self._pcgrad_param_allowed(name)
        ]

    @staticmethod
    def _dense_grads(grads, params):
        return [torch.zeros_like(param) if grad is None else grad.detach() for grad, param in zip(grads, params)]

    @staticmethod
    def _flatten_grads(grads):
        if not grads:
            return None
        return torch.cat([g.reshape(-1) for g in grads])

    @staticmethod
    def _project_pcgrad_task_gradients(task_grads, eps: float, seed: int):
        """Project multiple task gradients with deterministic, seeded PCGrad order."""
        task_count = len(task_grads)
        if task_count < 2:
            return task_grads, {"pcgrad_task_count": float(task_count), "pcgrad_pair_count": 0.0, "pcgrad_cosine": 0.0, "pcgrad_conflict": 0.0}

        pair_cosines = []
        conflict_pairs = 0
        active_pairs = 0
        for i in range(task_count):
            flat_i = torch.cat([g.reshape(-1) for g in task_grads[i]])
            norm_i = torch.linalg.vector_norm(flat_i)
            for j in range(i + 1, task_count):
                flat_j = torch.cat([g.reshape(-1) for g in task_grads[j]])
                norm_j = torch.linalg.vector_norm(flat_j)
                denom = norm_i * norm_j
                if float(norm_i.detach().item()) <= eps or float(norm_j.detach().item()) <= eps:
                    continue
                dot = torch.dot(flat_i, flat_j)
                pair_cosines.append(float((dot / denom.clamp_min(eps)).detach().item()))
                active_pairs += 1
                if float(dot.detach().item()) < 0.0:
                    conflict_pairs += 1

        projected = []
        for i, original_i in enumerate(task_grads):
            current = [g.clone() for g in original_i]
            peers = [j for j in range(task_count) if j != i]
            random.Random(int(seed) + i).shuffle(peers)
            for j in peers:
                reference = task_grads[j]
                dot = sum((gi * gj).sum() for gi, gj in zip(current, reference))
                norm_sq = sum((gj * gj).sum() for gj in reference)
                if float(dot.detach().item()) < 0.0 and float(norm_sq.detach().item()) > eps:
                    factor = dot / norm_sq.clamp_min(eps)
                    current = [gi - factor * gj for gi, gj in zip(current, reference)]
            projected.append(current)

        return projected, {
            "pcgrad_task_count": float(task_count),
            "pcgrad_pair_count": float(active_pairs),
            "pcgrad_cosine": sum(pair_cosines) / max(1, len(pair_cosines)),
            "pcgrad_conflict": conflict_pairs / max(1, active_pairs),
        }

    def _build_pcgrad_payload(
        self,
        ss_loss: torch.Tensor,
        contact_loss: torch.Tensor,
        af_loss: torch.Tensor,
        scale: float,
        contact_aux_loss: Optional[torch.Tensor] = None,
        turn_loss: Optional[torch.Tensor] = None,
        projection_seed: int = 0,
    ) -> Optional[dict]:
        if not self.pcgrad_enabled:
            return None

        named_params = self._get_pcgrad_named_params()
        if not named_params:
            if not self.pcgrad_warned_no_params:
                print(f"PCGrad: projection_scope={self.pcgrad_projection_scope} 未找到 shared trainable 参数，跳过投影。")
                self.pcgrad_warned_no_params = True
            return None
        params = [p for _, p in named_params]
        task_components = []
        if self.ss_task_enabled and float(self.ss_loss_weight) > 0.0 and isinstance(ss_loss, torch.Tensor):
            task_components.append(("ss", ss_loss * float(self.ss_loss_weight) * scale))
        if self.contact_task_enabled and float(self.contact_loss_weight) > 0.0 and isinstance(contact_loss, torch.Tensor):
            contact_component = contact_loss * float(self.contact_loss_weight)
            if isinstance(contact_aux_loss, torch.Tensor) and contact_aux_loss.requires_grad:
                contact_component = contact_component + contact_aux_loss
            task_components.append(("contact", contact_component * scale))
        if self.turn_task_enabled and float(self.turn_loss_weight) > 0.0 and isinstance(turn_loss, torch.Tensor):
            task_components.append(("turn", turn_loss * float(self.turn_loss_weight) * scale))
        task_components = [(name, loss) for name, loss in task_components if loss.requires_grad]
        if len(task_components) < 2:
            return None

        task_grads = []
        for _, component in task_components:
            grads = torch.autograd.grad(component, params, retain_graph=True, allow_unused=True)
            task_grads.append(self._dense_grads(grads, params))

        projected, stats = self._project_pcgrad_task_gradients(
            task_grads,
            eps=float(self.gradient_strategy_cfg.get("eps", 1.0e-12)),
            seed=int(projection_seed),
        )
        af_grads = [torch.zeros_like(p) for p in params]
        if isinstance(af_loss, torch.Tensor) and af_loss.requires_grad:
            af_grads = torch.autograd.grad(af_loss * scale, params, retain_graph=True, allow_unused=True)
            af_grads = self._dense_grads(af_grads, params)

        combined = [sum((task[pidx] for task in projected), torch.zeros_like(param)) + af_grads[pidx] for pidx, param in enumerate(params)]
        original = [sum((task[pidx] for task in task_grads), torch.zeros_like(param)) + af_grads[pidx] for pidx, param in enumerate(params)]
        flat_combined = self._flatten_grads(combined)
        flat_original = self._flatten_grads(original)
        eps = float(self.gradient_strategy_cfg.get("eps", 1.0e-12))
        projection_ratio = torch.linalg.vector_norm(flat_combined - flat_original) / torch.linalg.vector_norm(flat_original).clamp_min(eps)
        stats.update({
            "pcgrad_projection_ratio": float(projection_ratio.detach().item()),
            "pcgrad_param_count": float(sum(p.numel() for p in params)),
        })
        return {"params": params, "grads": combined, "stats": stats, "task_names": [name for name, _ in task_components]}

    @staticmethod
    def _snapshot_param_grads(params):
        return [p.grad.detach().clone() if p.grad is not None else None for p in params]

    @staticmethod
    def _replace_param_grads(params, grads, previous_grads):
        for param, grad, previous in zip(params, grads, previous_grads):
            new_grad = grad.detach()
            if previous is not None:
                new_grad = previous + new_grad
            param.grad = new_grad.to(device=param.device, dtype=param.dtype).clone()

    # ------------------------------------------------------------------
    # 训练 & 评估
    # ------------------------------------------------------------------

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = 0.0
        total_ss_loss = 0.0
        total_contact_loss = 0.0
        total_turn_loss = 0.0
        total_contact_distill_loss = 0.0
        total_contact_distill_raw_loss = 0.0
        total_contact_distill_pairs = 0.0
        total_contact_pairs = 0.0
        total_contact_pos_pairs = 0.0
        total_af_loss = 0.0
        total_af_kl = 0.0
        total_af_bi_reg = 0.0
        total_af_bi_tokens = 0.0
        total_pcgrad_cosine = 0.0
        total_pcgrad_conflict = 0.0
        total_pcgrad_projection_ratio = 0.0
        pcgrad_steps = 0
        total_correct = 0
        total_valid = 0
        num_batches = 0
        has_pending_grads = False
        warned_no_grad_loss = False
        last_batch_idx = -1

        self.optimizer.zero_grad()

        pbar = tqdm(
            self.train_loader, desc=f"Epoch {epoch+1}",
            leave=True, dynamic_ncols=True, unit="batch",
        )
        for batch_idx, batch in enumerate(pbar):
            if self.lambda_schedule_enabled and str(self.lambda_schedule_cfg.get("by", "epoch")).strip().lower() == "step":
                self.contact_loss_weight = float(self._resolve_contact_lambda_weight(epoch, batch_idx=batch_idx))
            last_batch_idx = batch_idx
            sequences = batch["sequences"]
            ss_labels = batch["ss_labels"].to(self.device)
            mask = batch["mask"].to(self.device)
            structure_coords = batch.get("structure_coords")
            if structure_coords is not None:
                structure_coords = structure_coords.to(self.device)

            if self.use_fp16:
                # 该分支不做 PCGrad 投影；__init__ 保证两者不会同时启用。
                assert not self.pcgrad_enabled, (
                    "PCGrad 未在 fp16 分支实现；应在 __init__ 关闭 fp16 或报错"
                )
                with autocast("cuda"):
                    outputs = self.model(sequences)
                    turn_loss = self._compute_turn_loss(outputs, batch)
                    ss_logits = outputs.get("ss_logits")
                    contact_logits = outputs.get("contact_logits")

                    min_len = min(ss_logits.shape[1], ss_labels.shape[1]) if ss_logits is not None else ss_labels.shape[1]
                    ss_logits = ss_logits[:, :min_len, :] if ss_logits is not None else None
                    ss_labels_trunc = ss_labels[:, :min_len]
                    mask_trunc = mask[:, :min_len]

                    if self.ss_task_enabled and ss_logits is not None:
                        ss_loss = self._compute_loss(ss_logits, ss_labels_trunc, mask_trunc)
                    else:
                        ss_loss = ss_labels_trunc.sum() * 0.0

                    contact_logs = {"contact_valid_pairs": 0.0, "contact_pos_pairs": 0.0}
                    if self.contact_task_enabled and contact_logits is not None and structure_coords is not None:
                        contact_len = min(contact_logits.shape[1], structure_coords.shape[1])
                        c_logits = contact_logits[:, :contact_len, :contact_len]
                        c_targets, _, c_bucket_masks = self._build_contact_targets(structure_coords, contact_len)
                        contact_loss, contact_logs = self._compute_contact_loss(c_logits, c_targets, c_bucket_masks)
                    else:
                        contact_loss = ss_labels_trunc.sum() * 0.0

                    if self.contact_distill_enabled and contact_logits is not None:
                        contact_distill_loss, contact_distill_logs = self._compute_contact_distillation_loss(
                            sequences=sequences,
                            student_contact_logits=contact_logits,
                        )
                    else:
                        contact_distill_loss = ss_labels_trunc.sum() * 0.0
                        contact_distill_logs = {}

                    if self.ss_task_enabled and ss_logits is not None:
                        af_loss, af_logs = self._compute_anti_forgetting_loss(
                            sequences=sequences,
                            student_logits=ss_logits,
                            ss_labels_trunc=ss_labels_trunc,
                            mask_trunc=mask_trunc,
                        )
                    else:
                        af_loss = ss_labels_trunc.sum() * 0.0
                        af_logs = {}

                    loss = (
                        (self.ss_loss_weight * ss_loss)
                        + (self.contact_loss_weight * contact_loss)
                        + af_loss
                        + contact_distill_loss
                        + (self.turn_loss_weight * turn_loss)
                    )
                    loss = loss / self.grad_accum_steps

                if isinstance(loss, torch.Tensor) and loss.requires_grad:
                    self.scaler.scale(loss).backward()
                    has_pending_grads = True
                elif not warned_no_grad_loss and not self.forward_only_mode:
                    print(
                        "警告: 当前 batch 的 loss 不包含梯度图，已跳过 backward/optimizer.step；"
                        "请检查是否启用了 probe_only，或当前 batch 是否缺少可监督目标。"
                    )
                    warned_no_grad_loss = True

                if ((batch_idx + 1) % self.grad_accum_steps == 0) and has_pending_grads:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                    self._step_scheduler()
                    self.global_step += 1
                    has_pending_grads = False
            else:
                outputs = self.model(sequences)
                turn_loss = self._compute_turn_loss(outputs, batch)
                ss_logits = outputs.get("ss_logits")
                contact_logits = outputs.get("contact_logits")

                min_len = min(ss_logits.shape[1], ss_labels.shape[1]) if ss_logits is not None else ss_labels.shape[1]
                ss_logits = ss_logits[:, :min_len, :] if ss_logits is not None else None
                ss_labels_trunc = ss_labels[:, :min_len]
                mask_trunc = mask[:, :min_len]

                if self.ss_task_enabled and ss_logits is not None:
                    ss_loss = self._compute_loss(ss_logits, ss_labels_trunc, mask_trunc)
                else:
                    ss_loss = ss_labels_trunc.sum() * 0.0

                contact_logs = {"contact_valid_pairs": 0.0, "contact_pos_pairs": 0.0}
                if self.contact_task_enabled and contact_logits is not None and structure_coords is not None:
                    contact_len = min(contact_logits.shape[1], structure_coords.shape[1])
                    c_logits = contact_logits[:, :contact_len, :contact_len]
                    c_targets, _, c_bucket_masks = self._build_contact_targets(structure_coords, contact_len)
                    contact_loss, contact_logs = self._compute_contact_loss(c_logits, c_targets, c_bucket_masks)
                else:
                    contact_loss = ss_labels_trunc.sum() * 0.0

                if self.contact_distill_enabled and contact_logits is not None:
                    contact_distill_loss, contact_distill_logs = self._compute_contact_distillation_loss(
                        sequences=sequences,
                        student_contact_logits=contact_logits,
                    )
                else:
                    contact_distill_loss = ss_labels_trunc.sum() * 0.0
                    contact_distill_logs = {}

                if self.ss_task_enabled and ss_logits is not None:
                    af_loss, af_logs = self._compute_anti_forgetting_loss(
                        sequences=sequences,
                        student_logits=ss_logits,
                        ss_labels_trunc=ss_labels_trunc,
                        mask_trunc=mask_trunc,
                    )
                else:
                    af_loss = ss_labels_trunc.sum() * 0.0
                    af_logs = {}

                loss = (
                    (self.ss_loss_weight * ss_loss)
                    + (self.contact_loss_weight * contact_loss)
                    + af_loss
                    + contact_distill_loss
                    + (self.turn_loss_weight * turn_loss)
                )
                loss = loss / self.grad_accum_steps
                if isinstance(loss, torch.Tensor) and loss.requires_grad:
                    pcgrad_payload = self._build_pcgrad_payload(
                        ss_loss=ss_loss,
                        contact_loss=contact_loss,
                        af_loss=af_loss,
                        scale=1.0 / max(1, self.grad_accum_steps),
                        contact_aux_loss=contact_distill_loss,
                        turn_loss=turn_loss,
                        projection_seed=self.seed + int(epoch) * 1000003 + int(batch_idx),
                    )
                    pcgrad_previous = (
                        self._snapshot_param_grads(pcgrad_payload["params"])
                        if pcgrad_payload is not None
                        else None
                    )
                    loss.backward()
                    if pcgrad_payload is not None:
                        self._replace_param_grads(
                            pcgrad_payload["params"],
                            pcgrad_payload["grads"],
                            pcgrad_previous,
                        )
                        stats = pcgrad_payload["stats"]
                        total_pcgrad_cosine += float(stats.get("pcgrad_cosine", 0.0))
                        total_pcgrad_conflict += float(stats.get("pcgrad_conflict", 0.0))
                        total_pcgrad_projection_ratio += float(stats.get("pcgrad_projection_ratio", 0.0))
                        pcgrad_steps += 1
                    has_pending_grads = True
                elif not warned_no_grad_loss and not self.forward_only_mode:
                    print(
                        "警告: 当前 batch 的 loss 不包含梯度图，已跳过 backward/optimizer.step；"
                        "请检查是否启用了 probe_only，或当前 batch 是否缺少可监督目标。"
                    )
                    warned_no_grad_loss = True

                if ((batch_idx + 1) % self.grad_accum_steps == 0) and has_pending_grads:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                    self._step_scheduler()
                    self.global_step += 1
                    has_pending_grads = False

            # 统计（训练阶段用 argmax 近似，避免 Viterbi 的额外开销）
            with torch.no_grad():
                if self.ss_task_enabled and ss_logits is not None:
                    pred_classes = ss_logits.argmax(dim=-1)
                    valid = (ss_labels_trunc != -1) & mask_trunc
                    correct = (pred_classes == ss_labels_trunc) & valid
                    total_correct += correct.sum().item()
                    total_valid += valid.sum().item()

            total_loss += loss.item() * self.grad_accum_steps
            total_ss_loss += float(ss_loss.detach().item()) if isinstance(ss_loss, torch.Tensor) else float(ss_loss)
            total_contact_loss += float(contact_loss.detach().item()) if isinstance(contact_loss, torch.Tensor) else float(contact_loss)
            total_turn_loss += float(turn_loss.detach().item()) if isinstance(turn_loss, torch.Tensor) else float(turn_loss)
            total_contact_distill_loss += (
                float(contact_distill_loss.detach().item())
                if isinstance(contact_distill_loss, torch.Tensor)
                else float(contact_distill_loss)
            )
            total_contact_distill_raw_loss += float(contact_distill_logs.get("contact_distill_raw_loss", 0.0))
            total_contact_distill_pairs += float(contact_distill_logs.get("contact_distill_valid_pairs", 0.0))
            total_contact_pairs += float(contact_logs.get("contact_valid_pairs", 0.0))
            total_contact_pos_pairs += float(contact_logs.get("contact_pos_pairs", 0.0))
            total_af_loss += float(af_loss.detach().item())
            total_af_kl += float(af_logs.get("anti_forgetting_kl", 0.0))
            total_af_bi_reg += float(af_logs.get("anti_forgetting_bi_recall_reg", 0.0))
            total_af_bi_tokens += float(af_logs.get("anti_forgetting_bi_tokens", 0.0))
            num_batches += 1

            avg_loss = total_loss / num_batches
            acc = total_correct / max(1, total_valid)
            lr_cur = self.optimizer.param_groups[0]["lr"]
            postfix = {
                "loss": f"{avg_loss:.4f}",
                "lr": f"{lr_cur:.2e}",
            }
            if self.ss_task_enabled:
                postfix["acc"] = f"{acc:.4f}"
            if self.contact_task_enabled:
                postfix["ct"] = f"{(total_contact_loss / max(1, num_batches)):.4f}"
            if self.contact_distill_enabled:
                postfix["ctd"] = f"{(total_contact_distill_loss / max(1, num_batches)):.4f}"
            if pcgrad_steps > 0:
                postfix["pcg"] = f"{(total_pcgrad_conflict / max(1, pcgrad_steps)):.2f}"
            pbar.set_postfix(**postfix, refresh=True)

        # 最后未满一个 accum 周期的梯度也要更新
        if num_batches > 0 and ((last_batch_idx + 1) % self.grad_accum_steps != 0) and has_pending_grads:
            if self.use_fp16:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            self.optimizer.zero_grad()
            self._step_scheduler()
            self.global_step += 1

        return {
            "train_loss": total_loss / max(1, num_batches),
            "train_ss_loss": total_ss_loss / max(1, num_batches),
            "train_contact_loss": total_contact_loss / max(1, num_batches),
            "train_turn_loss": total_turn_loss / max(1, num_batches),
            "train_contact_distill_loss": total_contact_distill_loss / max(1, num_batches),
            "train_contact_distill_raw_loss": total_contact_distill_raw_loss / max(1, num_batches),
            "train_contact_distill_valid_pairs": total_contact_distill_pairs / max(1, num_batches),
            "train_contact_valid_pairs": total_contact_pairs / max(1, num_batches),
            "train_contact_pos_pairs": total_contact_pos_pairs / max(1, num_batches),
            "train_ss_loss_weight": float(self.ss_loss_weight),
            "train_contact_loss_weight": float(self.contact_loss_weight),
            "train_anti_forgetting_loss": total_af_loss / max(1, num_batches),
            "train_anti_forgetting_kl": total_af_kl / max(1, num_batches),
            "train_anti_forgetting_bi_reg": total_af_bi_reg / max(1, num_batches),
            "train_anti_forgetting_bi_tokens": total_af_bi_tokens / max(1, num_batches),
            "train_pcgrad_cosine": total_pcgrad_cosine / max(1, pcgrad_steps),
            "train_pcgrad_conflict_ratio": total_pcgrad_conflict / max(1, pcgrad_steps),
            "train_pcgrad_projection_ratio": total_pcgrad_projection_ratio / max(1, pcgrad_steps),
            "train_pcgrad_steps": pcgrad_steps,
            "train_accuracy": total_correct / max(1, total_valid),
            "epoch": epoch,
            "global_step": self.global_step,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    @torch.no_grad()
    def evaluate(self, loader, split_name: str = "val", model: nn.Module = None) -> dict:
        eval_model = model if model is not None else self.model
        eval_model.eval()
        total_loss = 0.0
        total_ss_loss = 0.0
        total_contact_loss = 0.0
        total_turn_loss = 0.0
        turn_presence_cm = np.zeros((2, 2), dtype=np.int64)
        turn_subtype_cm = np.zeros((len(TURN_TYPE_NAMES), len(TURN_TYPE_NAMES)), dtype=np.int64)
        total_correct = 0
        total_valid = 0
        num_batches = 0

        num_classes = self.config.get("model", {}).get("num_classes", 8)
        class_correct = np.zeros(num_classes)
        class_total = np.zeros(num_classes)
        class_tp = np.zeros(num_classes)
        class_pred = np.zeros(num_classes)
        class_true = np.zeros(num_classes)
        class_tp_3 = np.zeros(3)
        class_pred_3 = np.zeros(3)
        class_true_3 = np.zeros(3)
        labels = self._get_label_names(num_classes)
        length_bins = self._resolve_length_bins()
        length_stats = {}
        for lo, hi in length_bins:
            bucket = f"{lo}+" if hi >= 10**9 else f"{lo}-{hi}"
            length_stats[bucket] = self._init_group_stats(num_classes)
        family_stats = {}

        # 评估时用标准 CE（不带 focal）；use_crf 时用 CRF NLL
        eval_criterion = nn.CrossEntropyLoss(ignore_index=-1)
        use_crf = self.config.get("model", {}).get("use_crf", False)
        contact_correct = 0.0
        contact_valid_pairs = 0.0
        contact_pos_pairs = 0.0
        contact_true_positive_pairs = 0.0
        contact_pred_pos_pairs = 0.0
        contact_metric_batches = 0
        contact_metric_samples = 0.0
        contact_metric_sums: Dict[str, float] = {}
        contact_threshold_counts = init_contact_threshold_counts(
            bucket_names=(self.contact_eval_cfg.get("range_buckets") or {}).keys(),
            thresholds=self.contact_eval_cfg.get("probability_thresholds"),
        )

        pbar = tqdm(loader, desc=f"评估 {split_name}", leave=False,
                    dynamic_ncols=True, unit="batch")
        for batch in pbar:
            sequences = batch["sequences"]
            ss_labels = batch["ss_labels"].to(self.device)
            mask = batch["mask"].to(self.device)
            lengths = batch.get("lengths")
            family_keys = batch.get("family_keys", ["unknown"] * len(sequences))
            structure_coords = batch.get("structure_coords")
            if structure_coords is not None:
                structure_coords = structure_coords.to(self.device)

            if self.use_fp16:
                with autocast("cuda"):
                    outputs = eval_model(sequences)
                    turn_loss = self._compute_turn_loss(outputs, batch)
                    ss_logits = outputs.get("ss_logits")
                    contact_logits = outputs.get("contact_logits")
            else:
                outputs = eval_model(sequences)
                turn_loss = self._compute_turn_loss(outputs, batch)
                ss_logits = outputs.get("ss_logits")
                contact_logits = outputs.get("contact_logits")

            if self.turn_task_enabled:
                presence_labels = batch["turn_presence_labels"].to(self.device)
                subtype_labels = batch["turn_type_labels"].to(self.device)
                pm = confusion_metrics(outputs["turn_presence_logits"], presence_labels, 2)
                tm = confusion_metrics(outputs["turn_type_logits"], subtype_labels, len(TURN_TYPE_NAMES))
                turn_presence_cm += np.asarray(pm["confusion_matrix"], dtype=np.int64)
                turn_subtype_cm += np.asarray(tm["confusion_matrix"], dtype=np.int64)

            min_len = min(ss_logits.shape[1], ss_labels.shape[1]) if ss_logits is not None else ss_labels.shape[1]
            ss_logits = ss_logits[:, :min_len, :] if ss_logits is not None else None
            ss_labels_trunc = ss_labels[:, :min_len]
            mask_trunc = mask[:, :min_len]

            if self.ss_task_enabled and ss_logits is not None:
                if use_crf:
                    ss_loss = self._compute_loss(ss_logits, ss_labels_trunc, mask_trunc, model=eval_model)
                else:
                    ss_loss = eval_criterion(
                        ss_logits.reshape(-1, ss_logits.shape[-1]),
                        ss_labels_trunc.reshape(-1),
                    )
            else:
                ss_loss = ss_labels_trunc.sum() * 0.0

            contact_logs = {"contact_valid_pairs": 0.0, "contact_pos_pairs": 0.0}
            if self.contact_task_enabled and contact_logits is not None and structure_coords is not None:
                contact_len = min(contact_logits.shape[1], structure_coords.shape[1])
                c_logits = contact_logits[:, :contact_len, :contact_len]
                c_targets, c_valid, c_bucket_masks = self._build_contact_targets(structure_coords, contact_len)
                contact_loss, contact_logs = self._compute_contact_loss(c_logits, c_targets, c_bucket_masks)
                if c_targets is not None and c_valid is not None:
                    c_probs = torch.sigmoid(c_logits)
                    c_pred = c_probs >= 0.5
                    c_true = c_targets > 0.5
                    c_supervised = c_targets >= 0.0
                    contact_correct += ((c_pred == c_true) & c_supervised).sum().item()
                    contact_true_positive_pairs += (c_pred & c_true & c_supervised).sum().item()
                    contact_pred_pos_pairs += (c_pred & c_supervised).sum().item()
                    metrics_batch = self._compute_contact_ranking_metrics(
                        probs=c_probs,
                        targets=c_targets,
                        valid_mask=c_valid,
                        range_bucket_masks=c_bucket_masks,
                        lengths=lengths,
                    )
                    # 按蛋白数加权累加。ranking 指标本身已是 batch 内 per-protein 均值，
                    # 乘回样本数即得到该 batch 的总和；最后除以总蛋白数就是严格的
                    # per-protein 平均（末批不满时优于 mean-of-batch-means）。
                    batch_samples = float(
                        metrics_batch.get(CONTACT_RANKING_SAMPLE_COUNT_KEY, 0.0)
                    )
                    for metric_key, metric_value in metrics_batch.items():
                        if metric_key in CONTACT_RANKING_NON_METRIC_KEYS:
                            continue
                        if isinstance(metric_value, (int, float)):
                            contact_metric_sums[metric_key] = (
                                contact_metric_sums.get(metric_key, 0.0)
                                + float(metric_value) * batch_samples
                            )
                    contact_metric_samples += batch_samples
                    contact_metric_batches += 1
                    threshold_counts_batch = compute_contact_threshold_counts(
                        probs=c_probs,
                        targets=c_targets,
                        valid_mask=c_valid,
                        range_bucket_masks=c_bucket_masks,
                        thresholds=self.contact_eval_cfg.get("probability_thresholds"),
                    )
                    contact_threshold_counts = accumulate_contact_threshold_counts(
                        contact_threshold_counts,
                        threshold_counts_batch,
                    )
            else:
                contact_loss = ss_labels_trunc.sum() * 0.0

            loss = (self.ss_loss_weight * ss_loss) + (self.contact_loss_weight * contact_loss) + (self.turn_loss_weight * turn_loss)

            if self.ss_task_enabled and ss_logits is not None:
                # 预测：use_crf 时用 Viterbi 解码，否则 argmax
                if use_crf:
                    # 与 CRF loss 一致：ignore 标签可出现在首位/中间；Viterbi
                    # 只能接收从首位开始连续有效的片段，故逐段解码。
                    crf_mask = ((ss_labels_trunc >= 0) & mask_trunc).bool()
                    pred_classes = ss_logits.argmax(dim=-1)
                    for batch_idx in range(crf_mask.shape[0]):
                        positions = torch.nonzero(crf_mask[batch_idx], as_tuple=False).flatten()
                        if positions.numel() == 0:
                            continue
                        split_at = torch.nonzero(
                            positions[1:] != positions[:-1] + 1, as_tuple=False
                        ).flatten() + 1
                        for run in torch.tensor_split(positions, split_at.tolist()):
                            start, end = int(run[0]), int(run[-1]) + 1
                            decoded = eval_model.crf.decode(
                                ss_logits[batch_idx : batch_idx + 1, start:end, :],
                                mask=torch.ones((1, end - start), dtype=torch.bool, device=self.device),
                            )[0]
                            pred_classes[batch_idx, start:end] = torch.as_tensor(
                                decoded, dtype=torch.long, device=self.device
                            )
                else:
                    pred_classes = ss_logits.argmax(dim=-1)

                valid = (ss_labels_trunc != -1) & mask_trunc
                correct = (pred_classes == ss_labels_trunc) & valid
                total_correct += correct.sum().item()
                total_valid += valid.sum().item()

                for c in range(num_classes):
                    c_mask = (ss_labels_trunc == c) & valid
                    class_total[c] += c_mask.sum().item()
                    class_correct[c] += ((pred_classes == c) & c_mask).sum().item()

                    pred_c = (pred_classes == c) & valid
                    class_true[c] += c_mask.sum().item()
                    class_pred[c] += pred_c.sum().item()
                    class_tp[c] += ((pred_classes == c) & c_mask).sum().item()

                if num_classes in {5, 8}:
                    valid_pred = pred_classes[valid].detach().cpu().numpy().astype(np.int64)
                    valid_label = ss_labels_trunc[valid].detach().cpu().numpy().astype(np.int64)
                    pred_3 = map_labels_to_ss3_array(valid_pred, num_classes)
                    label_3 = map_labels_to_ss3_array(valid_label, num_classes)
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
                    bucket = self._length_bucket_name(seq_len, length_bins)
                    if bucket not in length_stats:
                        length_stats[bucket] = self._init_group_stats(num_classes)
                    self._accumulate_group_stats(length_stats[bucket], true_i, pred_i, num_classes)

                    fam = str(family_keys[i]) if i < len(family_keys) else "unknown"
                    if fam not in family_stats:
                        family_stats[fam] = self._init_group_stats(num_classes)
                    self._accumulate_group_stats(family_stats[fam], true_i, pred_i, num_classes)

            total_loss += loss.item()
            total_ss_loss += float(ss_loss.detach().item()) if isinstance(ss_loss, torch.Tensor) else float(ss_loss)
            total_contact_loss += float(contact_loss.detach().item()) if isinstance(contact_loss, torch.Tensor) else float(contact_loss)
            total_turn_loss += float(turn_loss.detach().item()) if isinstance(turn_loss, torch.Tensor) else float(turn_loss)
            contact_valid_pairs += float(contact_logs.get("contact_valid_pairs", 0.0))
            contact_pos_pairs += float(contact_logs.get("contact_pos_pairs", 0.0))
            num_batches += 1

            pbar.set_postfix(
                **({
                    "loss": f"{total_loss/max(1,num_batches):.4f}",
                    **(
                        {"acc": f"{total_correct/max(1,total_valid):.4f}"}
                        if self.ss_task_enabled else {}
                    ),
                    **(
                        {"ct": f"{total_contact_loss/max(1,num_batches):.4f}"}
                        if self.contact_task_enabled else {}
                    ),
                }),
                refresh=True,
            )

        class_acc = {}
        class_metrics = {}
        for c in range(num_classes):
            label = labels[c] if c < len(labels) else str(c)
            class_acc[label] = class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0

            tp = class_tp[c]
            pred_c = class_pred[c]
            true_c = class_true[c]
            precision = tp / pred_c if pred_c > 0 else 0.0
            recall = tp / true_c if true_c > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            class_metrics[label] = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": int(true_c),
            }

        total_tp = class_tp.sum()
        total_pred = class_pred.sum()
        total_true = class_true.sum()
        micro_precision = total_tp / total_pred if total_pred > 0 else 0.0
        micro_recall = total_tp / total_true if total_true > 0 else 0.0
        micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                    if (micro_precision + micro_recall) > 0 else 0.0)

        valid_precisions = [class_metrics[labels[c]]["precision"] for c in range(num_classes) if class_true[c] > 0]
        valid_recalls = [class_metrics[labels[c]]["recall"] for c in range(num_classes) if class_true[c] > 0]
        macro_precision = float(np.mean(valid_precisions)) if valid_precisions else 0.0
        macro_recall = float(np.mean(valid_recalls)) if valid_recalls else 0.0
        macro_f1 = (2 * macro_precision * macro_recall / (macro_precision + macro_recall)
                    if (macro_precision + macro_recall) > 0 else 0.0)
        bi_support = {
            "B": int(class_true[labels.index("B")]) if "B" in labels else 0,
            "I": int(class_true[labels.index("I")]) if "I" in labels else 0,
        }
        bi_support["B_plus_I"] = bi_support["B"] + bi_support["I"]

        length_report = {}
        for bucket_name, stats in length_stats.items():
            summary = self._summarize_group_stats(stats, labels)
            if summary:
                length_report[bucket_name] = summary

        family_rows = []
        for fam, stats in family_stats.items():
            summary = self._summarize_group_stats(stats, labels)
            if summary:
                summary["family"] = fam
                family_rows.append(summary)
        family_rows.sort(key=lambda x: x.get("support", 0), reverse=True)
        top_k = int((self.config.get("evaluation", {}) or {}).get("family_top_k", 20))
        family_top = family_rows[:max(1, top_k)]
        if not self.ss_task_enabled:
            class_acc = {}
            class_metrics = {}
            bi_support = {}
            length_report = {}
            family_top = []
        contact_metric_div = max(1.0, float(contact_metric_samples))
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
        result = {
            f"{split_name}_loss": total_loss / max(1, num_batches),
            f"{split_name}_ss_loss": total_ss_loss / max(1, num_batches),
            f"{split_name}_contact_loss": total_contact_loss / max(1, num_batches),
            f"{split_name}_turn_loss": total_turn_loss / max(1, num_batches),
            f"{split_name}_accuracy": total_correct / max(1, total_valid),
            f"{split_name}_class_accuracy": class_acc,
            f"{split_name}_total_residues": int(total_valid),
            f"{split_name}_micro_precision": float(micro_precision),
            f"{split_name}_micro_recall": float(micro_recall),
            f"{split_name}_micro_f1": float(micro_f1),
            f"{split_name}_macro_precision": float(macro_precision),
            f"{split_name}_macro_recall": float(macro_recall),
            f"{split_name}_macro_f1": float(macro_f1),
            f"{split_name}_bi_support": bi_support,
            f"{split_name}_stratified_length": length_report,
            f"{split_name}_stratified_family_top": family_top,
            f"{split_name}_class_metrics": class_metrics,
            f"{split_name}_contact_accuracy": float(contact_correct / max(1.0, contact_valid_pairs)),
            f"{split_name}_contact_true_accuracy": contact_true_accuracy,
            f"{split_name}_contact_true_pairs": float(contact_pos_pairs),
            f"{split_name}_contact_valid_pairs": float(contact_valid_pairs),
            f"{split_name}_contact_pos_pairs": float(contact_pos_pairs),
            f"{split_name}_contact_true_positive_pairs": float(contact_true_positive_pairs),
            f"{split_name}_contact_pred_positive_pairs": float(contact_pred_pos_pairs),
            f"{split_name}_contact_positive_precision": contact_positive_precision,
            f"{split_name}_contact_positive_recall": contact_positive_recall,
            f"{split_name}_contact_positive_f1": contact_positive_f1,
            f"{split_name}_contact_threshold_metrics": summarize_contact_threshold_counts(
                contact_threshold_counts,
                bucket_names=(self.contact_eval_cfg.get("range_buckets") or {}).keys(),
                thresholds=self.contact_eval_cfg.get("probability_thresholds"),
            ),
        }
        if self.selection_metric_v2_cfg.get("ss_score_weights", {}).get("t_hegtc_family_macro_f1"):
            if (num_classes != 5 or loader.dataset.ss5_mapping_name != "hegtc"
                    or loader.dataset.frozen_family_by_row is None):
                raise ValueError("T_HEGTC family selection requires HEGTC and frozen CATH superfamily IDs")
            value, used, undefined = self._family_t_f1(family_stats, labels.index("T"))
            result[f"{split_name}_t_hegtc_family_macro_f1"] = value
            result[f"{split_name}_t_hegtc_families_defined"] = used
            result[f"{split_name}_t_hegtc_families_undefined"] = undefined
        if self.turn_task_enabled:
            def summarize_turn_cm(cm):
                return summarize_confusion_matrix(cm)
            if self.turn_loss_weights.get("presence", 1.0) > 0:
                result[f"{split_name}_turn_presence_metrics"] = summarize_turn_cm(turn_presence_cm)
            if self.turn_loss_weights.get("subtype", 1.0) > 0:
                subtype_summary = summarize_turn_cm(turn_subtype_cm)
                subtype_summary["class_names"] = list(TURN_TYPE_NAMES)
                result[f"{split_name}_turn_subtype_metrics"] = subtype_summary
        for metric_key, metric_value in contact_metric_means.items():
            result[f"{split_name}_{metric_key}"] = metric_value

        if self.ss_task_enabled and num_classes in {5, 8}:
            total_true_3 = class_true_3.sum()
            total_tp_3 = class_tp_3.sum()
            accuracy_3 = total_tp_3 / total_true_3 if total_true_3 > 0 else 0.0

            class_acc_3 = {}
            class_metrics_3 = {}
            for c, label in enumerate(SS3_LABELS):
                tp = class_tp_3[c]
                pred_c = class_pred_3[c]
                true_c = class_true_3[c]
                precision = tp / pred_c if pred_c > 0 else 0.0
                recall = tp / true_c if true_c > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                class_acc_3[label] = float(recall)
                class_metrics_3[label] = {
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1),
                    "support": int(true_c),
                }

            micro_p3 = class_tp_3.sum() / class_pred_3.sum() if class_pred_3.sum() > 0 else 0.0
            micro_r3 = class_tp_3.sum() / class_true_3.sum() if class_true_3.sum() > 0 else 0.0
            micro_f1_3 = 2 * micro_p3 * micro_r3 / (micro_p3 + micro_r3) if (micro_p3 + micro_r3) > 0 else 0.0
            macro_p3 = float(np.mean([class_metrics_3[label]["precision"] for label in SS3_LABELS]))
            macro_r3 = float(np.mean([class_metrics_3[label]["recall"] for label in SS3_LABELS]))
            macro_f1_3 = 2 * macro_p3 * macro_r3 / (macro_p3 + macro_r3) if (macro_p3 + macro_r3) > 0 else 0.0

            result[f"{split_name}_accuracy_3class"] = float(accuracy_3)
            result[f"{split_name}_class_accuracy_3class"] = class_acc_3
            result[f"{split_name}_micro_precision_3class"] = float(micro_p3)
            result[f"{split_name}_micro_recall_3class"] = float(micro_r3)
            result[f"{split_name}_micro_f1_3class"] = float(micro_f1_3)
            result[f"{split_name}_macro_precision_3class"] = float(macro_p3)
            result[f"{split_name}_macro_recall_3class"] = float(macro_r3)
            result[f"{split_name}_macro_f1_3class"] = float(macro_f1_3)
            result[f"{split_name}_class_metrics_3class"] = class_metrics_3

        return result

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        epoch: int,
        is_best_selection: bool = False,
        is_best_ss_score: bool = False,
        is_best_contact_score: bool = False,
        is_best_acc: bool = False,
        is_best_macro_f1: bool = False,
        patience_counter: int = 0,
    ):
        """保存检查点（仅含可训练参数 + 优化器状态）。
        freeze_non_smoother 时保存推理用完整状态 LoRA+classifier+smoother，便于评估一次性加载。"""
        if self.config.get("freeze_non_smoother", False) or self.config.get("freeze_non_classifier", False):
            model_sd = self.model.get_inference_state_dict()
        else:
            model_sd = self.model.get_trainable_state_dict()
        if self.config.get("adapter_warmup_epochs", 0):
            # A first-epoch checkpoint must reproduce the adapters even while frozen.
            adapter_ids = {id(parameter) for parameter in self.warmup_adapters}
            for name, parameter in self.model.named_parameters():
                if id(parameter) in adapter_ids:
                    model_sd[name] = parameter.detach()
        state = {
            "epoch": epoch,
            "model_state_dict": model_sd,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_selection_score": self.best_selection_score,
            "best_selection_epoch": self.best_selection_epoch,
            "best_val_acc": self.best_val_acc,
            "best_val_acc_epoch": self.best_val_acc_epoch,
            "best_macro_f1": self.best_macro_f1,
            "best_macro_f1_epoch": self.best_macro_f1_epoch,
            "best_ss_score": self.best_ss_score,
            "best_ss_score_epoch": self.best_ss_score_epoch,
            "best_contact_score": self.best_contact_score,
            "best_contact_score_epoch": self.best_contact_score_epoch,
            "best_epoch": self.best_selection_epoch,
            "config": self.config,
            "global_step": self.global_step,
            "patience_counter": patience_counter,
            "swa_enabled": self.swa_enabled,
            "swa_num_updates": self.swa_num_updates,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "metrics_version": self.metrics_version,
            "split_fingerprints": getattr(self, "split_fingerprints", {}),
            "contact_metric_semantics": contact_metric_semantics(),
        }
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.scaler is not None:
            state["scaler_state_dict"] = self.scaler.state_dict()
        if self.swa_enabled and self.swa_model is not None and self.swa_num_updates > 0:
            state["swa_model_state_dict"] = self.swa_model.module.state_dict()

        torch.save(state, self.output_dir / "latest_model.pt")

        if is_best_selection:
            torch.save(state, self.output_dir / "best_model.pt")
            torch.save(state, self.output_dir / "best_joint_model.pt")
            torch.save(state, self.output_dir / "best_selection_model.pt")
            print(f"  💾 保存最佳组合指标模型 (score={self.best_selection_score:.4f})")
        if is_best_ss_score:
            torch.save(state, self.output_dir / "best_ss_model.pt")
            print(f"  💾 保存最佳SS评分模型 (ss_score={self.best_ss_score:.4f})")
        if is_best_contact_score:
            torch.save(state, self.output_dir / "best_contact_model.pt")
            print(f"  💾 保存最佳Contact评分模型 (contact_score={self.best_contact_score:.4f})")
        if is_best_acc:
            torch.save(state, self.output_dir / "best_acc_model.pt")
            print(f"  💾 保存最佳准确率模型 (val_acc={self.best_val_acc:.4f})")
        if is_best_macro_f1:
            torch.save(state, self.output_dir / "best_macro_f1_model.pt")
            print(f"  💾 保存最佳 Macro-F1 模型 (val_macro_f1={self.best_macro_f1:.4f})")

        if (epoch + 1) % 10 == 0:
            torch.save(state, self.output_dir / f"model_epoch_{epoch+1}.pt")

        self._append_checkpoint_event(
            {
                "event": "save_checkpoint",
                "epoch": int(epoch + 1),
                "best_selection_score": float(self.best_selection_score),
                "best_selection_epoch": int(self.best_selection_epoch),
                "best_ss_score": float(self.best_ss_score),
                "best_ss_score_epoch": int(self.best_ss_score_epoch),
                "best_contact_score": float(self.best_contact_score),
                "best_contact_score_epoch": int(self.best_contact_score_epoch),
                "best_val_acc": float(self.best_val_acc),
                "best_macro_f1": float(self.best_macro_f1),
                "is_best_selection": bool(is_best_selection),
                "is_best_ss_score": bool(is_best_ss_score),
                "is_best_contact_score": bool(is_best_contact_score),
                "is_best_acc": bool(is_best_acc),
                "is_best_macro_f1": bool(is_best_macro_f1),
                "patience_counter": int(patience_counter),
            }
        )

    def load_checkpoint(self, path: Path) -> Tuple[int, int]:
        """从检查点恢复 (断点续训)"""
        ckpt = torch.load(path, map_location=self.device)
        self._load_filtered_state_dict(self.model, ckpt["model_state_dict"], strict=False)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.best_selection_score = ckpt.get("best_selection_score", ckpt.get("best_val_acc", 0.0))
        self.best_selection_epoch = ckpt.get("best_selection_epoch", ckpt.get("best_epoch", 0))
        self.best_val_acc = ckpt.get("best_val_acc", 0.0)
        self.best_val_acc_epoch = ckpt.get("best_val_acc_epoch", ckpt.get("best_epoch", 0))
        self.best_macro_f1 = ckpt.get("best_macro_f1", 0.0)
        self.best_macro_f1_epoch = ckpt.get("best_macro_f1_epoch", 0)
        self.best_ss_score = ckpt.get("best_ss_score", ckpt.get("best_macro_f1", 0.0))
        self.best_ss_score_epoch = ckpt.get("best_ss_score_epoch", ckpt.get("best_macro_f1_epoch", 0))
        self.best_contact_score = ckpt.get(
            "best_contact_score",
            ckpt.get("best_selection_score", ckpt.get("best_val_acc", 0.0)),
        )
        self.best_contact_score_epoch = ckpt.get(
            "best_contact_score_epoch",
            ckpt.get("best_selection_epoch", ckpt.get("best_epoch", 0)),
        )
        self.best_epoch = self.best_selection_epoch
        self.global_step = ckpt.get("global_step", 0)
        last_epoch = ckpt.get("epoch", -1)

        if self.scheduler is not None and "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.scaler is not None and ckpt.get("scaler_state_dict"):
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if self.swa_enabled and self.swa_model is not None:
            self.swa_num_updates = int(ckpt.get("swa_num_updates", 0))
            swa_sd = ckpt.get("swa_model_state_dict", None)
            if swa_sd is not None:
                self.swa_model.module.load_state_dict(swa_sd, strict=False)

        patience_counter = ckpt.get("patience_counter", 0)
        self.resume_checkpoint_path = str(path)
        self._write_run_manifest()
        print(f"已从检查点恢复: epoch={last_epoch+1}, "
              f"best_selection_score={self.best_selection_score:.4f}, "
              f"best_ss_score={self.best_ss_score:.4f}, "
              f"best_contact_score={self.best_contact_score:.4f}, "
              f"best_val_acc={self.best_val_acc:.4f}, "
              f"best_macro_f1={self.best_macro_f1:.4f}, "
              f"global_step={self.global_step}")
        return last_epoch + 1, patience_counter

    def log_metrics(self, metrics: dict):
        payload = dict(metrics)
        payload["timestamp"] = datetime.now().isoformat()
        payload["run_id"] = self.run_id
        payload["session_id"] = self.session_id
        payload["metrics_version"] = self.metrics_version
        with open(self.session_log_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if self.session_log_file != self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 主训练循环
    # ------------------------------------------------------------------

    def train(self, start_epoch: int = 0, patience_counter: int = 0):
        epochs = self.config.get("epochs", 30)
        early_stop_patience = self.config.get("early_stop_patience", 10)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(self.output_dir / "config.yaml", "w") as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

        eff_batch = (self.config.get("data", {}).get("batch_size", 4)
                     * self.grad_accum_steps)
        print(f"\n{'='*60}")
        print(f"开始训练: epoch {start_epoch+1} ~ {epochs}")
        print(f"有效批大小: {eff_batch} "
              f"(batch_size={self.config.get('data',{}).get('batch_size',4)} "
              f"× accum={self.grad_accum_steps})")
        print(f"输出目录: {self.output_dir}")
        print(f"{'='*60}\n")

        for epoch in range(start_epoch, epochs):
            t0 = time.time()
            self._set_loss_weights_for_epoch(epoch)
            self._apply_epoch_training_strategy(epoch)
            print(f"\nEpoch {epoch+1}/{epochs}")
            if self.contact_task_enabled and self.lambda_schedule_enabled:
                print(
                    f"  当前 loss 权重: ss={self.ss_loss_weight:.4f}, "
                    f"contact={self.contact_loss_weight:.4f}"
                )

            train_metrics = self.train_epoch(epoch)
            val_metrics = self.evaluate(self.val_loader, "val")
            val_selection = self._compute_selection_target(val_metrics, split_name="val")
            val_metrics.update(val_selection)
            elapsed = time.time() - t0

            all_metrics = {**train_metrics, **val_metrics, "epoch_time": elapsed}
            self.log_metrics(all_metrics)

            val_acc = val_metrics["val_accuracy"]
            val_macro_f1 = val_metrics["val_macro_f1"]
            val_selection_score = val_metrics["val_selection_score"]
            val_ss_score = self._coerce_float(val_metrics.get("val_ss_score", val_selection_score), val_selection_score)
            val_contact_score = self._coerce_float(val_metrics.get("val_contact_score", 0.0), 0.0)
            if self.ss_task_enabled:
                if self.selection_metric_v2_enabled:
                    recall_labels = []
                    for metric_name in (self.selection_metric_v2_cfg.get("ss_score_weights", {}) or {}):
                        metric_name = str(metric_name)
                        if metric_name.startswith("recall_"):
                            recall_labels.append(metric_name.split("_", 1)[1])
                else:
                    sel_cfg = self.config.get("selection_metric", {}) or {}
                    recall_labels = [
                        str(x).strip() for x in sel_cfg.get(
                            "class_recall_labels",
                            ["B", "I"] if int(self.config.get("model", {}).get("num_classes", 8)) == 8 else [],
                        )
                        if str(x).strip()
                    ]
                recall_items = [
                    f"{label}:{val_metrics.get(f'val_recall_{label}', 0.0):.4f}"
                    for label in recall_labels
                ]
                recall_str = f" val_recall=[{', '.join(recall_items)}]" if recall_items else ""
                print(f"  Epoch {epoch+1}: "
                      f"train_loss={train_metrics['train_loss']:.4f} "
                      f"train_acc={train_metrics['train_accuracy']:.4f} "
                      f"val_acc={val_acc:.4f} "
                      f"val_macro_f1={val_macro_f1:.4f}"
                      f"{recall_str} "
                      f"val_ss_score={val_ss_score:.4f} "
                      f"val_contact_score={val_contact_score:.4f} "
                      f"val_score={val_selection_score:.4f} "
                      f"time={elapsed:.1f}s")

                class_acc = val_metrics.get("val_class_accuracy", {})
                if class_acc:
                    class_str = " | ".join(f"{k}:{v:.3f}" for k, v in class_acc.items())
                    print(f"  各类准确率: {class_str}")
                bi_support = val_metrics.get("val_bi_support", {})
                if bi_support:
                    print(
                        "  B/I 支撑数: "
                        f"B={bi_support.get('B', 0)}, I={bi_support.get('I', 0)}, "
                        f"B+I={bi_support.get('B_plus_I', 0)}"
                    )
                length_report = val_metrics.get("val_stratified_length", {})
                if length_report:
                    length_str = " | ".join(
                        f"{k}:acc={v.get('accuracy', 0.0):.3f},mF1={v.get('macro_f1', 0.0):.3f},n={v.get('support', 0)}"
                        for k, v in length_report.items()
                    )
                    print(f"  长度分层: {length_str}")
            elif self.contact_task_enabled:
                val_contact_acc = self._coerce_float(val_metrics.get("val_contact_accuracy", 0.0), 0.0)
                val_contact_ap = self._coerce_float(
                    val_metrics.get("val_contact_ap_long_range", val_metrics.get("val_contact_ap", 0.0)),
                    0.0,
                )
                print(f"  Epoch {epoch+1}: "
                      f"train_loss={train_metrics['train_loss']:.4f} "
                      f"train_contact_loss={train_metrics['train_contact_loss']:.4f} "
                      f"val_contact_loss={val_metrics['val_contact_loss']:.4f} "
                      f"val_contact_acc={val_contact_acc:.4f} "
                      f"val_contact_ap={val_contact_ap:.4f} "
                      f"val_score={val_selection_score:.4f} "
                      f"time={elapsed:.1f}s")
            else:
                print(f"  Epoch {epoch+1}: "
                      f"train_loss={train_metrics['train_loss']:.4f} "
                      f"val_loss={val_metrics['val_loss']:.4f} "
                      f"val_score={val_selection_score:.4f} "
                      f"time={elapsed:.1f}s")

            current_epoch = epoch + 1
            if (
                self.swa_enabled
                and self.swa_model is not None
                and current_epoch >= self.swa_start
                and ((current_epoch - self.swa_start) % self.swa_freq == 0)
            ):
                self.swa_model.update_parameters(self.model)
                self.swa_num_updates += 1
                print(f"  SWA 更新完成 (累计 {self.swa_num_updates} 次)")

            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_selection_score)

            is_best_selection = val_selection_score > self.best_selection_score
            is_best_ss_score = val_ss_score > self.best_ss_score
            is_best_contact_score = val_contact_score > self.best_contact_score
            if is_best_selection:
                self.best_selection_score = val_selection_score
                self.best_selection_epoch = epoch + 1
                self.best_epoch = self.best_selection_epoch
                patience_counter = 0
            else:
                patience_counter += 1
            if is_best_ss_score:
                self.best_ss_score = val_ss_score
                self.best_ss_score_epoch = epoch + 1
            if is_best_contact_score:
                self.best_contact_score = val_contact_score
                self.best_contact_score_epoch = epoch + 1

            is_best_acc = val_acc > self.best_val_acc
            if is_best_acc:
                self.best_val_acc = val_acc
                self.best_val_acc_epoch = epoch + 1

            is_best_macro_f1 = val_macro_f1 > self.best_macro_f1
            if is_best_macro_f1:
                self.best_macro_f1 = val_macro_f1
                self.best_macro_f1_epoch = epoch + 1

            self._append_selection_history(
                {
                    "epoch": int(epoch + 1),
                    "global_step": int(self.global_step),
                    "lr": self._coerce_float(train_metrics.get("lr", self.optimizer.param_groups[0]["lr"]), 0.0),
                    "train_loss": self._coerce_float(train_metrics.get("train_loss", 0.0), 0.0),
                    "train_accuracy": self._coerce_float(train_metrics.get("train_accuracy", 0.0), 0.0),
                    "train_contact_loss": self._coerce_float(train_metrics.get("train_contact_loss", 0.0), 0.0),
                    "val_loss": self._coerce_float(val_metrics.get("val_loss", 0.0), 0.0),
                    "val_accuracy": self._coerce_float(val_metrics.get("val_accuracy", 0.0), 0.0),
                    "val_macro_f1": self._coerce_float(val_metrics.get("val_macro_f1", 0.0), 0.0),
                    "val_selection_score": self._coerce_float(val_selection_score, 0.0),
                    "val_ss_score": self._coerce_float(val_ss_score, 0.0),
                    "val_contact_score": self._coerce_float(val_contact_score, 0.0),
                    "val_contact_ap_long_range": self._coerce_float(val_metrics.get("val_contact_ap_long_range", 0.0), 0.0),
                    "val_contact_p_at_l": self._coerce_float(val_metrics.get("val_contact_p_at_l", 0.0), 0.0),
                    "val_contact_medium_p_at_l": self._coerce_float(val_metrics.get("val_contact_medium_p_at_l", 0.0), 0.0),
                    "val_contact_long_p_at_l": self._coerce_float(val_metrics.get("val_contact_long_p_at_l", 0.0), 0.0),
                    "best_selection_score": self._coerce_float(self.best_selection_score, 0.0),
                    "best_selection_epoch": int(self.best_selection_epoch),
                    "best_ss_score": self._coerce_float(self.best_ss_score, 0.0),
                    "best_ss_score_epoch": int(self.best_ss_score_epoch),
                    "best_contact_score": self._coerce_float(self.best_contact_score, 0.0),
                    "best_contact_score_epoch": int(self.best_contact_score_epoch),
                }
            )

            self.save_checkpoint(
                epoch,
                is_best_selection=is_best_selection,
                is_best_ss_score=is_best_ss_score,
                is_best_contact_score=is_best_contact_score,
                is_best_acc=is_best_acc,
                is_best_macro_f1=is_best_macro_f1,
                patience_counter=patience_counter,
            )

            if patience_counter >= early_stop_patience:
                print(f"\n早停: {early_stop_patience} epochs 无提升")
                break

        if self.test_loader.dataset.test_sealed:
            with (self.output_dir / "validation_only_results.json").open("w", encoding="utf-8") as handle:
                json.dump({"run_id": self.run_id, "best_selection_epoch": self.best_selection_epoch,
                           "split": self.test_loader.dataset.split_fingerprint(),
                           "test_evaluated": False}, handle, indent=2)
            return

        # 最终测试
        print(f"\n{'='*60}")
        if self.ss_task_enabled:
            print(
                "训练完成! "
                f"最佳组合指标: {self.best_selection_score:.4f} (epoch {self.best_selection_epoch}), "
                f"最佳SS评分: {self.best_ss_score:.4f} (epoch {self.best_ss_score_epoch}), "
                f"最佳Contact评分: {self.best_contact_score:.4f} (epoch {self.best_contact_score_epoch}), "
                f"最佳准确率: {self.best_val_acc:.4f} (epoch {self.best_val_acc_epoch}), "
                f"最佳Macro-F1: {self.best_macro_f1:.4f} (epoch {self.best_macro_f1_epoch})"
            )
        else:
            print(
                "训练完成! "
                f"最佳组合指标: {self.best_selection_score:.4f} (epoch {self.best_selection_epoch})"
            )
        print(f"{'='*60}")

        best_path = self.output_dir / "best_model.pt"
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location=self.device)
            self._load_filtered_state_dict(self.model, best_ckpt["model_state_dict"], strict=False)

        test_metrics = self.evaluate(self.test_loader, "test")
        test_metrics.update(self._compute_selection_target(test_metrics, split_name="test"))
        print(f"\n测试集结果:")
        if self.ss_task_enabled:
            print(f"  准确率: {test_metrics['test_accuracy']:.4f}")
            print(f"  损失: {test_metrics['test_loss']:.4f}")

            class_acc = test_metrics.get("test_class_accuracy", {})
            if class_acc:
                print(f"  各类准确率:")
                for k, v in class_acc.items():
                    print(f"    {k}: {v:.4f}")
            if self.contact_task_enabled:
                print(
                    "  Contact:      "
                    f"Acc={test_metrics.get('test_contact_accuracy', 0.0):.4f}  "
                    f"TrueAcc={test_metrics.get('test_contact_true_accuracy', 0.0):.4f}  "
                    f"True={test_metrics.get('test_contact_true_pairs', test_metrics.get('test_contact_pos_pairs', 0.0)):.0f}  "
                    f"TP={test_metrics.get('test_contact_true_positive_pairs', 0.0):.0f}  "
                    f"P@L={test_metrics.get('test_contact_p_at_l', 0.0):.4f}  "
                    f"AP-LR={test_metrics.get('test_contact_ap_long_range', 0.0):.4f}"
                )
        elif self.contact_task_enabled:
            print(f"  Contact 损失: {test_metrics['test_contact_loss']:.4f}")
            print(f"  Contact 准确率: {test_metrics.get('test_contact_accuracy', 0.0):.4f}")
            print(f"  Contact 真值准确率: {test_metrics.get('test_contact_true_accuracy', 0.0):.4f}")
            print(f"  Contact 真实数量: {test_metrics.get('test_contact_true_pairs', test_metrics.get('test_contact_pos_pairs', 0.0)):.0f}")
            print(f"  Contact P@L: {test_metrics.get('test_contact_p_at_l', 0.0):.4f}")
            print(f"  Contact AP-LR: {test_metrics.get('test_contact_ap_long_range', 0.0):.4f}")
        else:
            print(f"  损失: {test_metrics['test_loss']:.4f}")

        swa_metrics = None
        swa_test_comparison = {}
        swa_external_metrics = None
        swa_external_comparison = {}
        external_results = None
        if self.swa_enabled and self.swa_model is not None and self.swa_num_updates > 0:
            if self.swa_update_bn:
                self._refresh_swa_batchnorm()
            swa_metrics = self.evaluate(self.test_loader, "test_swa", model=self.swa_model.module)
            swa_metrics.update(self._compute_selection_target(swa_metrics, split_name="test_swa"))
            print(f"\nSWA 测试集结果:")
            print(f"  准确率: {swa_metrics['test_swa_accuracy']:.4f}")
            print(f"  损失: {swa_metrics['test_swa_loss']:.4f}")
            if self.contact_task_enabled:
                print(
                    "  SWA Contact:  "
                    f"Acc={swa_metrics.get('test_swa_contact_accuracy', 0.0):.4f}  "
                    f"TrueAcc={swa_metrics.get('test_swa_contact_true_accuracy', 0.0):.4f}  "
                    f"True={swa_metrics.get('test_swa_contact_true_pairs', swa_metrics.get('test_swa_contact_pos_pairs', 0.0)):.0f}  "
                    f"TP={swa_metrics.get('test_swa_contact_true_positive_pairs', 0.0):.0f}"
                )
            swa_test_comparison = self._compare_metric_groups(test_metrics, swa_metrics)
            if self.config.get("freeze_non_smoother", False) or self.config.get("freeze_non_classifier", False):
                swa_model_sd = self.swa_model.module.get_inference_state_dict()
            else:
                swa_model_sd = self.swa_model.module.get_trainable_state_dict()
            swa_state = {
                "model_state_dict": swa_model_sd,
                "config": self.config,
                "swa_num_updates": self.swa_num_updates,
            }
            torch.save(swa_state, self.output_dir / "swa_model.pt")
            print("  💾 已保存 SWA 模型: swa_model.pt")

        final_results = {
            "best_selection_score": self.best_selection_score,
            "best_selection_epoch": self.best_selection_epoch,
            "best_val_accuracy": self.best_val_acc,
            "best_val_accuracy_epoch": self.best_val_acc_epoch,
            "best_macro_f1": self.best_macro_f1,
            "best_macro_f1_epoch": self.best_macro_f1_epoch,
            "best_ss_score": self.best_ss_score,
            "best_ss_score_epoch": self.best_ss_score_epoch,
            "best_contact_score": self.best_contact_score,
            "best_contact_score_epoch": self.best_contact_score_epoch,
            "best_epoch": self.best_selection_epoch,
            "test_metrics": test_metrics,
            "swa_test_metrics": swa_metrics,
            "swa_vs_best_test_comparison": swa_test_comparison,
            "external_test_metrics": None,
            "swa_external_test_metrics": None,
            "swa_vs_best_external_test_comparison": {},
            "external_test_metrics_by_dataset": {},
            "swa_external_test_metrics_by_dataset": {},
            "swa_vs_best_external_test_comparison_by_dataset": {},
            "swa_retention_v2": None,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "metrics_version": self.metrics_version,
            "split_fingerprints": getattr(self, "split_fingerprints", {}),
            "contact_metric_semantics": contact_metric_semantics(),
            "config": self.config,
        }

        # 外部测试集评估
        external_test_metrics = None
        external_metrics_by_dataset: Dict[str, Dict[str, object]] = {}
        swa_external_metrics_by_dataset: Dict[str, Dict[str, object]] = {}
        swa_external_comparison_by_dataset: Dict[str, Dict[str, Optional[float]]] = {}
        external_summary_by_dataset: Dict[str, object] = {}
        swa_external_summary_by_dataset: Dict[str, object] = {}
        external_result_files: Dict[str, str] = {}
        if getattr(self, "external_test_loaders", None):
            eval_cameo_dir = PROJECT_ROOT / "ss_prediction" / "eval_cameo"
            eval_cameo_subdir = self.config.get("external_eval_subdir")
            if eval_cameo_subdir:
                eval_cameo_dir = eval_cameo_dir / eval_cameo_subdir
            eval_cameo_dir.mkdir(parents=True, exist_ok=True)
            config_name = self.config.get("output_dir", "unknown").split("/")[-1]
            external_results_by_dataset: Dict[str, Dict[str, object]] = {}
            aggregate_file = eval_cameo_dir / f"{config_name}_all_external_results.json"

            for idx, (dataset_name, dataset_info) in enumerate(self.external_test_loaders.items()):
                display_name = str(dataset_info.get("display_name", dataset_name))
                print(f"\n{'='*60}")
                print(f"外部测试集 [{display_name}] 评估")
                print(f"{'='*60}")

                split_name = "external_test" if idx == 0 else f"external_test_{dataset_name}"
                metrics = self.evaluate(dataset_info["loader"], split_name)
                metrics.update(self._compute_selection_target(metrics, split_name=split_name))
                self._print_eval_summary(metrics, split_name, f"外部测试集 [{display_name}]")
                external_metrics_by_dataset[dataset_name] = metrics
                if idx == 0:
                    external_test_metrics = metrics

                result_file = eval_cameo_dir / f"{config_name}_{dataset_name}_results.json"
                external_result_files[dataset_name] = str(result_file)
                payload = self._external_result_payload(
                    config_name=config_name,
                    dataset_name=dataset_name,
                    dataset_info=dataset_info,
                    external_metrics=metrics,
                    split_name=split_name,
                    test_metrics=test_metrics,
                )
                external_results_by_dataset[dataset_name] = payload

                if self.swa_enabled and self.swa_model is not None and self.swa_num_updates > 0:
                    swa_split_name = "external_test_swa" if idx == 0 else f"external_test_swa_{dataset_name}"
                    swa_metrics_ext = self.evaluate(
                        dataset_info["loader"], swa_split_name, model=self.swa_model.module
                    )
                    swa_metrics_ext.update(
                        self._compute_selection_target(swa_metrics_ext, split_name=swa_split_name)
                    )
                    self._print_eval_summary(swa_metrics_ext, swa_split_name, f"SWA 外部测试集 [{display_name}]")
                    swa_external_metrics_by_dataset[dataset_name] = swa_metrics_ext
                    comparison = self._compare_eval_splits(
                        metrics,
                        swa_metrics_ext,
                        base_split=split_name,
                        compare_split=swa_split_name,
                        alias_prefix="external_",
                    )
                    swa_external_comparison_by_dataset[dataset_name] = comparison
                    payload["swa_external_test_metrics"] = swa_metrics_ext
                    payload["swa_vs_best_external_test_comparison"] = comparison
                    if idx == 0:
                        swa_external_metrics = swa_metrics_ext
                        swa_external_comparison = self._compare_metric_groups(metrics, swa_metrics_ext)

                with open(result_file, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                print(f"\n💾 外部测试结果已保存: {result_file}")

            external_summary_by_dataset = self._summarize_external_metrics_by_dataset(
                external_metrics_by_dataset,
                dataset_infos=self.external_test_loaders,
                swa=False,
            )
            if swa_external_metrics_by_dataset:
                swa_external_summary_by_dataset = self._summarize_external_metrics_by_dataset(
                    swa_external_metrics_by_dataset,
                    dataset_infos=self.external_test_loaders,
                    swa=True,
                )
            external_results = {
                "config_name": config_name,
                "external_test_results_by_dataset": external_results_by_dataset,
                "external_test_metrics_by_dataset": external_metrics_by_dataset,
                "swa_external_test_metrics_by_dataset": swa_external_metrics_by_dataset,
                "swa_vs_best_external_test_comparison_by_dataset": swa_external_comparison_by_dataset,
                "external_test_summary_by_dataset": external_summary_by_dataset,
                "swa_external_test_summary_by_dataset": swa_external_summary_by_dataset,
                "external_result_files": external_result_files,
                "test_metrics": test_metrics,
                "run_id": self.run_id,
                "session_id": self.session_id,
                "metrics_version": self.metrics_version,
                "config": self.config,
            }
            with open(aggregate_file, "w", encoding="utf-8") as f:
                json.dump(external_results, f, indent=2, ensure_ascii=False)
            print(f"\n💾 外部测试聚合结果已保存: {aggregate_file}")

        primary_external_metrics = external_test_metrics
        primary_swa_external_metrics = swa_external_metrics
        if primary_external_metrics is None and external_metrics_by_dataset:
            primary_external_metrics = next(iter(external_metrics_by_dataset.values()))
        if primary_swa_external_metrics is None and swa_external_metrics_by_dataset:
            primary_swa_external_metrics = next(iter(swa_external_metrics_by_dataset.values()))

        swa_retention = self._evaluate_swa_retention(
            test_metrics=test_metrics,
            swa_metrics=swa_metrics,
            external_metrics=primary_external_metrics,
            swa_external_metrics=primary_swa_external_metrics,
            external_summary=external_summary_by_dataset,
            swa_external_summary=swa_external_summary_by_dataset,
            external_comparison_by_dataset=swa_external_comparison_by_dataset,
        )
        if swa_retention is not None:
            keep_swa = bool((swa_retention.get("recommendation") or {}).get("keep_swa", False))
            preferred = (swa_retention.get("recommendation") or {}).get("preferred_checkpoint", "best")
            observed = swa_retention.get("observed", {}) or {}
            print(
                "\nSWA 保留规则判定: "
                f"keep_swa={keep_swa}, preferred={preferred}, "
                f"delta_joint={observed.get('delta_joint_like')}, "
                f"delta_ext_macro_f1={observed.get('delta_external_macro_f1')}, "
                f"contact_drop={observed.get('contact_score_drop')}, "
                f"worst_drop={observed.get('worst_dataset_drop')}"
            )
            with open(self.output_dir / "swa_retention_decision.json", "w", encoding="utf-8") as f:
                json.dump(swa_retention, f, indent=2, ensure_ascii=False)
            if external_results is not None:
                external_results["swa_retention_v2"] = swa_retention
                if aggregate_file.parent.exists():
                    with open(aggregate_file, "w", encoding="utf-8") as f:
                        json.dump(external_results, f, indent=2, ensure_ascii=False)

        final_results["external_test_metrics"] = external_test_metrics
        final_results["swa_external_test_metrics"] = swa_external_metrics
        final_results["swa_vs_best_external_test_comparison"] = swa_external_comparison
        final_results["external_test_metrics_by_dataset"] = external_metrics_by_dataset
        final_results["swa_external_test_metrics_by_dataset"] = swa_external_metrics_by_dataset
        final_results["swa_vs_best_external_test_comparison_by_dataset"] = swa_external_comparison_by_dataset
        final_results["external_test_summary_by_dataset"] = external_summary_by_dataset
        final_results["swa_external_test_summary_by_dataset"] = swa_external_summary_by_dataset
        final_results["external_test_results"] = external_results
        final_results["swa_retention_v2"] = swa_retention
        with open(self.output_dir / "final_results.json", "w", encoding="utf-8") as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description="二级结构预测模型训练 (v2 LoRA)")

    parser.add_argument("--config", type=str, default=None, help="YAML 配置文件")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--num_classes", type=int, default=None, choices=[3, 5, 8])
    parser.add_argument("--esm_model", type=str, default=None,
                        help="ESM HuggingFace 模型名或本地路径")
    parser.add_argument("--lora_r", type=int, default=None, help="LoRA rank")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--resume", type=str, default=None,
                        help="断点续训: checkpoint 目录或 .pt 文件路径")

    return parser.parse_args()


def main():
    args = parse_args()

    # 加载配置（相对路径依次尝试：当前路径、项目根、ss_prediction/configs/）
    default_config_path = PROJECT_ROOT / "ss_prediction" / "configs" / "esm2_3b_lora.yaml"
    if args.config:
        p = Path(args.config)
        if p.is_absolute() and p.exists():
            config_path = p
        elif p.exists():
            config_path = p.resolve()
        elif (PROJECT_ROOT / p).exists():
            config_path = (PROJECT_ROOT / p).resolve()
        elif (PROJECT_ROOT / "ss_prediction" / "configs" / p.name).exists():
            config_path = (PROJECT_ROOT / "ss_prediction" / "configs" / p.name).resolve()
        else:
            config_path = None
    elif default_config_path.exists():
        config_path = default_config_path
    else:
        config_path = None

    if config_path is not None and config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        print(f"加载配置: {config_path}")
    else:
        config = {}
        if args.config:
            print(f"警告: 未找到配置文件 {args.config}，使用默认配置")

    # 命令行覆盖
    if args.data_dir:
        config.setdefault("data", {})["data_dir"] = args.data_dir
    if args.batch_size:
        config.setdefault("data", {})["batch_size"] = args.batch_size
    if args.max_length:
        config.setdefault("model", {})["max_length"] = args.max_length
    if args.num_workers is not None:
        config.setdefault("data", {})["num_workers"] = args.num_workers
    if args.num_classes:
        config.setdefault("model", {})["num_classes"] = args.num_classes
    if args.esm_model:
        config.setdefault("model", {})["esm_model_name"] = args.esm_model
    if args.lora_r:
        config.setdefault("lora", {})["r"] = args.lora_r
    if args.epochs:
        config["epochs"] = args.epochs
    if args.lr:
        config.setdefault("optimizer", {})["lr"] = args.lr
    if args.output_dir:
        config["output_dir"] = args.output_dir

    dc = config.setdefault("data", {})
    data_dir = dc.get("data_dir")
    if data_dir and not Path(data_dir).is_absolute():
        dc["data_dir"] = str(PROJECT_ROOT / data_dir)

    # 输出目录：相对路径一律解析为相对项目根，避免受 cwd 影响
    out_dir = config.get("output_dir", "ss_prediction/checkpoints/esm2_3b_lora")
    if out_dir and not Path(out_dir).is_absolute():
        config["output_dir"] = str((PROJECT_ROOT / out_dir).resolve())

    if args.no_fp16:
        config["use_fp16"] = False
    # 仅当「断点续训」且未配置 pretrained_checkpoint 时，用 resume 路径覆盖 output_dir
    if args.resume and not config.get("pretrained_checkpoint"):
        resume_path = Path(args.resume)
        if resume_path.is_dir():
            config["output_dir"] = str(resume_path.resolve())
        else:
            config["output_dir"] = str(resume_path.parent.resolve())

    # 设备
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print(f"使用设备: {device}")

    # 训练
    trainer = SSTrainer(config, device)
    start_epoch = 0
    patience_counter = 0
    if args.resume:
        resume_path = Path(args.resume)
        ckpt_path = resume_path / "latest_model.pt" if resume_path.is_dir() else resume_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"检查点不存在: {ckpt_path}")
        start_epoch, patience_counter = trainer.load_checkpoint(ckpt_path)
    trainer.train(start_epoch=start_epoch, patience_counter=patience_counter)


if __name__ == "__main__":
    main()
