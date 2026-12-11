"""
二级结构预测模型 v3 (兼容 v2)

架构: Sequence -> ESM2 (LoRA/DoRA) -> Linear 分类头 -> [Smoother/CRF]
- 使用 fair-esm 加载 ESM2 预训练权重（本地缓存）
- 使用 HuggingFace PEFT 实现 LoRA/DoRA 微调
- 支持 Focal Loss + Label Smoothing + Class Weights
- 支持 Conv1d 或 Bi-SSM (Bi-Mamba) 平滑器
- 可选 torchcrf 线性链 CRF（pytorch-crf）
"""

import torch
from ss_prediction.models.turn_multitask import TurnWindowHeads
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import inspect
import math

import esm as fair_esm
from peft import LoraConfig, get_peft_model

from ss_prediction.data.ss_mapping import SS3_LABELS, SS5_LABELS, SS8_LABELS, get_label_names

try:
    from torchcrf import CRF as TorchCRF
    _HAS_TORCHCRF = True
except ImportError:
    _HAS_TORCHCRF = False

try:
    from mamba_ssm import Mamba
    _HAS_MAMBA_SSM = True
except Exception:
    # mamba-ssm may raise runtime errors at import time when no CUDA driver is available.
    # Fall back to non-Mamba smoothers in that case.
    Mamba = None
    _HAS_MAMBA_SSM = False

_ESM2_LOADERS = {
    "esm2_t6_8M_UR50D": fair_esm.pretrained.esm2_t6_8M_UR50D,
    "esm2_t12_35M_UR50D": fair_esm.pretrained.esm2_t12_35M_UR50D,
    "esm2_t30_150M_UR50D": fair_esm.pretrained.esm2_t30_150M_UR50D,
    "esm2_t33_650M_UR50D": fair_esm.pretrained.esm2_t33_650M_UR50D,
    "esm2_t36_3B_UR50D": fair_esm.pretrained.esm2_t36_3B_UR50D,
    "esm2_t48_15B_UR50D": fair_esm.pretrained.esm2_t48_15B_UR50D,
}


class FocalLoss(nn.Module):
    """
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * CE(p, y)

    支持 label smoothing 和 class weights (alpha)。
    当 gamma=0 且无 label_smoothing 时退化为标准 CrossEntropyLoss。
    """

    def __init__(
        self,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        weight: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [N, C]
            targets: [N]
        """
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        logits = logits[valid]
        targets = targets[valid]

        log_probs = F.log_softmax(logits, dim=-1)

        nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        if self.label_smoothing > 0:
            smooth_loss = -log_probs.mean(dim=-1)
            ce = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        else:
            ce = nll

        with torch.no_grad():
            p_t = log_probs.exp().gather(1, targets.unsqueeze(1)).squeeze(1)
            focal_weight = (1.0 - p_t) ** self.gamma

        loss = focal_weight * ce

        if self.weight is not None:
            alpha_t = self.weight.to(logits.device)[targets]
            loss = loss * alpha_t

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LogitAdjustmentLoss(nn.Module):
    """
    Logit Adjustment Loss (Menon et al., ICLR 2021)

    调整后的交叉熵:  L(x, y) = CE(logits + τ·log(π), y)

    其中 π 是训练集类别先验分布，τ 控制调整强度。
    理论上保证 Bayes-optimal 分类器在长尾分布下的 Fisher 一致性。
    """

    def __init__(
        self,
        class_freq: torch.Tensor,
        tau: float = 1.0,
        label_smoothing: float = 0.0,
        ignore_index: int = -1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.tau = tau
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction

        freq = class_freq.float().clamp(min=1.0)
        prior = freq / freq.sum()
        self.register_buffer("log_prior", torch.log(prior))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        logits = logits[valid]
        targets = targets[valid]

        log_prior = self.log_prior.to(device=logits.device, dtype=logits.dtype)
        adjusted = logits + self.tau * log_prior
        return F.cross_entropy(
            adjusted, targets,
            label_smoothing=self.label_smoothing,
            reduction=self.reduction,
        )


class FocalLogitAdjustmentLoss(nn.Module):
    """
    Focal Loss + Logit Adjustment 组合。

    先对 logits 做 Logit Adjustment（加 τ·log(π)），
    再施加 Focal 权重 (1 - p_t)^γ，兼顾长尾校正与难样本聚焦。

    L(x, y) = (1 - p_t)^γ · CE(logits + τ·log(π), y)
    """

    def __init__(
        self,
        class_freq: torch.Tensor,
        tau: float = 1.0,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        ignore_index: int = -1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.tau = tau
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction

        freq = class_freq.float().clamp(min=1.0)
        prior = freq / freq.sum()
        self.register_buffer("log_prior", torch.log(prior))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        logits = logits[valid]
        targets = targets[valid]

        log_prior = self.log_prior.to(device=logits.device, dtype=logits.dtype)
        adjusted = logits + self.tau * log_prior
        log_probs = F.log_softmax(adjusted, dim=-1)

        nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        if self.label_smoothing > 0:
            smooth_loss = -log_probs.mean(dim=-1)
            ce = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        else:
            ce = nll

        with torch.no_grad():
            p_t = log_probs.exp().gather(1, targets.unsqueeze(1)).squeeze(1)
            focal_weight = (1.0 - p_t) ** self.gamma

        loss = focal_weight * ce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LocalSmoother(nn.Module):
    """
    Zero-Init Residual Conv1d 局部平滑器。

    对分类头输出的 logits 施加轻量级序列上下文平滑：
      output = logits + Conv1d(logits)

    Zero-Init 保证：初始时 conv 权重和偏置全零，conv(x) = 0，
    因此 output = logits，第一步推理与原始模型完全一致。
    后续训练只更新此层，原始模型参数保持冻结。
    """

    def __init__(self, num_classes: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            num_classes, num_classes, kernel_size,
            padding=padding, bias=True,
        )
        # Zero-Init：确保训练起点与原始模型输出完全一致
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, C] logits
        Returns:
            [B, L, C] smoothed logits（残差连接）
        """
        residual = x
        x = x.transpose(1, 2)   # [B, C, L]
        x = self.conv(x)
        x = x.transpose(1, 2)   # [B, L, C]
        return residual + x


class BiLSTMSmoother(nn.Module):
    """
    1 层零初始化残差 BiLSTM 平滑器。

    结构: x -> in_proj -> BiLSTM(1层) -> out_proj(zero-init) -> residual + delta
    与 Bi-SSM 的 LSTM 备选结构一致，但作为独立 smoother 类型，不依赖 mamba-ssm。
    """

    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_proj = nn.Linear(num_classes, hidden_size)
        self.lstm = nn.LSTM(
            hidden_size,
            hidden_size,
            batch_first=True,
            bidirectional=True,
            num_layers=1,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_proj = nn.Linear(2 * hidden_size, num_classes)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.in_proj(x)
        h_cat, _ = self.lstm(h)
        h_cat = self.dropout(h_cat)
        delta = self.out_proj(h_cat)
        return residual + delta


class BiSSMSmoother(nn.Module):
    """
    双向 SSM 平滑器（Bi-SSM）。

    当已安装 mamba-ssm 时使用 Mamba 核；否则自动回退到 BiLSTM 实现（无需额外依赖）。
    结构: x -> in_proj -> [Mamba_fwd + Mamba_bwd 或 BiLSTM] -> out_proj -> residual + delta
    out_proj 采用 Zero-Init，确保训练初始输出与原始 logits 一致。
    """

    def __init__(
        self,
        num_classes: int,
        d_model: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self._use_mamba = _HAS_MAMBA_SSM and (Mamba is not None)
        self.in_proj = nn.Linear(num_classes, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_proj = nn.Linear(2 * d_model, num_classes)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        if self._use_mamba:
            self.norm_fwd = nn.LayerNorm(d_model)
            self.norm_bwd = nn.LayerNorm(d_model)
            self.mamba_fwd = Mamba(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
            )
            self.mamba_bwd = Mamba(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
            )
            self.lstm = None
        else:
            self.norm_fwd = None
            self.norm_bwd = None
            self.mamba_fwd = None
            self.mamba_bwd = None
            self.lstm = nn.LSTM(
                d_model,
                d_model,
                batch_first=True,
                bidirectional=True,
                num_layers=1,
                dropout=0.0,
            )
            print(
                "BiSSMSmoother: 未检测到 mamba-ssm，使用 BiLSTM 备选实现；"
                "若需 Mamba 核可尝试: pip install 预编译 wheel 或从源码编译。"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.in_proj(x)

        if self._use_mamba:
            h_fwd = self.mamba_fwd(self.norm_fwd(h))
            h_rev = torch.flip(h, dims=[1])
            h_bwd = self.mamba_bwd(self.norm_bwd(h_rev))
            h_bwd = torch.flip(h_bwd, dims=[1])
            h_cat = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            h_cat, _ = self.lstm(h)

        h_cat = self.dropout(h_cat)
        delta = self.out_proj(h_cat)
        return residual + delta


class GVPLocalRefiner(nn.Module):
    """
    轻量 GVP-style 局部 refinement。

    这里不依赖真实坐标；向量通道由 residue embedding 学习得到，再用向量范数和
    gate 回写 scalar 通道。它提供的是可端到端推理的 geometry-inspired prior，
    不是需要已知结构坐标的完整 GVP 图网络。
    """

    def __init__(
        self,
        scalar_dim: int,
        vector_channels: int = 16,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.05,
        kernel_size: int = 5,
    ):
        super().__init__()
        hidden_dim = hidden_dim or scalar_dim
        padding = max(0, int(kernel_size) // 2)
        self.scalar_dim = int(scalar_dim)
        self.vector_channels = int(vector_channels)
        self.norm = nn.LayerNorm(scalar_dim)
        self.local_conv = nn.Sequential(
            nn.Conv1d(scalar_dim, scalar_dim, kernel_size=kernel_size, padding=padding, groups=1),
            nn.GELU(),
            nn.Conv1d(scalar_dim, scalar_dim, kernel_size=1),
        )
        self.to_vectors = nn.Linear(scalar_dim, vector_channels * 3)
        self.vector_gate = nn.Linear(scalar_dim, vector_channels)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim + vector_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, scalar_dim),
        )
        nn.init.zeros_(self.scalar_mlp[-1].weight)
        nn.init.zeros_(self.scalar_mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        local = self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + local

        vectors = self.to_vectors(h).view(h.shape[0], h.shape[1], self.vector_channels, 3)
        gate = torch.sigmoid(self.vector_gate(h)).unsqueeze(-1)
        vectors = vectors * gate
        vector_norm = torch.sqrt(torch.clamp((vectors * vectors).sum(dim=-1), min=1e-8))

        delta = self.scalar_mlp(torch.cat([h, vector_norm], dim=-1))
        return residual + delta


class SSAdvancedHead(nn.Module):
    """BiLSTM + GVP-style refinement + MLP SS head."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        lstm_hidden: int = 256,
        lstm_layers: int = 1,
        dropout: float = 0.1,
        use_gvp: bool = True,
        use_lstm: bool = True,
        gvp_vector_channels: int = 16,
        gvp_hidden_dim: Optional[int] = None,
        gvp_dropout: float = 0.05,
        gvp_kernel_size: int = 5,
        mlp_hidden_dim: Optional[int] = 512,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.use_lstm = bool(use_lstm)
        if self.use_lstm:
            self.lstm = nn.LSTM(
                input_dim,
                lstm_hidden,
                batch_first=True,
                bidirectional=True,
                num_layers=max(1, int(lstm_layers)),
                dropout=dropout if int(lstm_layers) > 1 else 0.0,
            )
        else:
            self.lstm = None
            self.pointwise_projection = nn.Linear(input_dim, 2 * lstm_hidden)
        feat_dim = 2 * lstm_hidden
        self.gvp = (
            GVPLocalRefiner(
                scalar_dim=feat_dim,
                vector_channels=gvp_vector_channels,
                hidden_dim=gvp_hidden_dim,
                dropout=gvp_dropout,
                kernel_size=gvp_kernel_size,
            )
            if use_gvp
            else nn.Identity()
        )
        mlp_hidden_dim = int(mlp_hidden_dim or feat_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, num_classes),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        h = self.input_dropout(self.input_norm(embeddings))
        h = self.lstm(h)[0] if self.use_lstm else self.pointwise_projection(h)
        h = self.gvp(h)
        return self.mlp(h)


class PairResBlock2D(nn.Module):
    """2D 残差块（用于 pairwise/contact 特征）。"""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class PairTriangleLiteBlock(nn.Module):
    """
    Triangle update 的轻量近似。

    完整 Evoformer triangle multiplication/attention 显存和算力成本很高。这里用
    row/column 聚合为每个 pair 注入全局三角上下文，作为 2D ResNet 的低成本替代。
    """

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.mix = nn.Sequential(
            nn.Conv2d(3 * channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        row_ctx = h.mean(dim=3, keepdim=True).expand_as(h)
        col_ctx = h.mean(dim=2, keepdim=True).expand_as(h)
        delta = self.mix(torch.cat([h, row_ctx, col_ctx], dim=1))
        return x + self.dropout(delta)


class ContactPairHead(nn.Module):
    """轻量 2D contact 预测头，输出 [B, L, L] logits。"""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        block_type: str = "res2d",
        dropout: float = 0.0,
    ):
        super().__init__()
        block_type = str(block_type).strip().lower()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
        )
        blocks = []
        for _ in range(max(1, num_blocks)):
            if block_type in {"triangle_lite", "triangle"}:
                blocks.append(PairTriangleLiteBlock(hidden_channels, dropout=dropout))
            elif block_type in {"res2d_triangle", "triangle_res2d"}:
                blocks.append(PairResBlock2D(hidden_channels))
                blocks.append(PairTriangleLiteBlock(hidden_channels, dropout=dropout))
            else:
                blocks.append(PairResBlock2D(hidden_channels))
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)

    def forward(self, pair_feat: torch.Tensor) -> torch.Tensor:
        x = self.stem(pair_feat)
        x = self.blocks(x)
        logits = self.head(x).squeeze(1)
        logits = 0.5 * (logits + logits.transpose(-1, -2))
        return logits


class PairToNodeFeedback(nn.Module):
    """
    将 2D contact/pair 表征回流到 residue embedding。

    用预测 contact 概率归一化为邻接权重，做 residue-level message passing；
    可选地把 2D pair state 的行聚合也投影回 node。
    """

    def __init__(
        self,
        node_dim: int,
        pair_channels: int = 0,
        hidden_dim: int = 128,
        dropout: float = 0.05,
        use_pair_state: bool = True,
        topk_ratio: Optional[object] = None,
        min_seq_sep: int = 0,
    ):
        super().__init__()
        self.use_pair_state = bool(use_pair_state and pair_channels > 0)
        self.topk_ratio = topk_ratio
        self.min_seq_sep = max(0, int(min_seq_sep or 0))
        self.node_norm = nn.LayerNorm(node_dim)
        self.value_proj = nn.Linear(node_dim, hidden_dim)
        self.pair_proj = nn.Linear(pair_channels, hidden_dim) if self.use_pair_state else None

        in_dim = node_dim + hidden_dim + (hidden_dim if self.use_pair_state else 0)
        self.delta = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, node_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def _resolve_topk(self, length: int) -> int:
        raw = self.topk_ratio
        if raw is None or raw == "":
            return 0
        if isinstance(raw, str):
            text = raw.strip().upper()
            if text == "L":
                return length
            if text.startswith("L/"):
                try:
                    denom = float(text.split("/", 1)[1])
                    return max(1, int(math.ceil(length / denom)))
                except Exception:
                    return 0
            try:
                value = float(text)
            except ValueError:
                return 0
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return 0
        if value <= 0:
            return 0
        if value <= 1:
            return max(1, int(math.ceil(length * value)))
        return min(length, int(value))

    def forward(
        self,
        node_embeddings: torch.Tensor,
        contact_logits: torch.Tensor,
        pair_state: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.node_norm(node_embeddings)
        probs = torch.sigmoid(torch.nan_to_num(contact_logits, nan=0.0, posinf=20.0, neginf=-20.0))
        if node_mask is not None:
            valid_pair = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
            probs = probs.masked_fill(~valid_pair, 0.0)
        if probs.shape[-1] == probs.shape[-2]:
            eye = torch.eye(probs.shape[-1], device=probs.device, dtype=torch.bool).unsqueeze(0)
            probs = probs.masked_fill(eye, 0.0)
            if self.min_seq_sep > 0:
                idx = torch.arange(probs.shape[-1], device=probs.device)
                seq_sep = (idx.view(1, -1) - idx.view(-1, 1)).abs()
                probs = probs.masked_fill(seq_sep.unsqueeze(0) < self.min_seq_sep, 0.0)
        topk = self._resolve_topk(probs.shape[-1])
        if 0 < topk < probs.shape[-1]:
            top_values, top_indices = torch.topk(probs, k=topk, dim=-1)
            sparse_probs = torch.zeros_like(probs)
            probs = sparse_probs.scatter(-1, top_indices, top_values)
        weights = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        values = self.value_proj(h)
        node_msg = torch.bmm(weights, values)
        parts = [h, node_msg]

        if self.use_pair_state and pair_state is not None:
            if node_mask is not None:
                valid = node_mask.to(dtype=pair_state.dtype).unsqueeze(1).unsqueeze(2)
                pair_summary = (pair_state * valid).sum(dim=-1)
                denom = node_mask.to(dtype=pair_state.dtype).sum(dim=-1).view(-1, 1, 1).clamp_min(1.0)
                pair_summary = pair_summary / denom
            else:
                pair_summary = pair_state.mean(dim=-1)
            pair_summary = pair_summary.transpose(1, 2)
            parts.append(self.pair_proj(pair_summary))
        elif self.use_pair_state:
            parts.append(torch.zeros_like(node_msg))

        fused = torch.cat(parts, dim=-1)
        delta = self.delta(fused)
        gate = self.gate(fused)
        return node_embeddings + gate * delta


class ContactLinearHead(nn.Module):
    """最简 1x1 卷积 contact 头，输出 [B, L, L] logits。"""

    def __init__(self, in_channels: int):
        super().__init__()
        self.head = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

    def forward(self, pair_feat: torch.Tensor) -> torch.Tensor:
        logits = self.head(pair_feat).squeeze(1)
        logits = 0.5 * (logits + logits.transpose(-1, -2))
        return logits


class SSPredictionModel(nn.Module):
    """
    二级结构预测模型 v2

    Pipeline: Sequence -> ESM2 (LoRA/DoRA via PEFT) -> Linear Head -> [Smoother]

    特性:
    - fair-esm 加载预训练 ESM2（本地缓存，无需联网）
    - HuggingFace PEFT 实现 LoRA/DoRA 微调
    - 简洁的 Linear / MLP 分类头（后续可扩展 CRF）
    - 可选 LocalSmoother/BiSSMSmoother：均支持 Zero-Init 残差起步
    - 仅保存可训练参数 (LoRA + Head + Smoother)
    """

    SS8_LABELS = SS8_LABELS
    SS5_LABELS = SS5_LABELS
    SS3_LABELS = SS3_LABELS

    @staticmethod
    def _infer_attention_heads(model: nn.Module) -> int:
        candidates = [
            getattr(model, "attention_heads", None),
            getattr(model, "num_attention_heads", None),
            getattr(model, "num_heads", None),
        ]
        for value in candidates:
            if value is not None:
                try:
                    value_int = int(value)
                except (TypeError, ValueError):
                    continue
                if value_int > 0:
                    return value_int

        layers = getattr(model, "layers", None)
        if layers is not None and len(layers) > 0:
            layer0 = layers[0]
            attn_mod = getattr(layer0, "self_attn", None)
            if attn_mod is not None:
                for attr in ("num_heads", "attention_heads"):
                    value = getattr(attn_mod, attr, None)
                    if value is not None:
                        try:
                            value_int = int(value)
                        except (TypeError, ValueError):
                            continue
                        if value_int > 0:
                            return value_int

            for attr in ("attention_heads", "num_attention_heads", "num_heads"):
                value = getattr(layer0, attr, None)
                if value is not None:
                    try:
                        value_int = int(value)
                    except (TypeError, ValueError):
                        continue
                    if value_int > 0:
                        return value_int

        raise RuntimeError("无法从 ESM 模型推断 attention heads 数量")

    def __init__(
        self,
        esm_model_name: str = "esm2_t36_3B_UR50D",
        num_classes: int = 8,
        max_length: int = 1024,
        dropout: float = 0.1,
        use_lora: bool = True,
        use_dora: bool = False,
        peft_method: str = "lora",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list] = None,
        head_hidden_dim: Optional[int] = None,
        use_crf: bool = False,
        smoother_kernel_size: int = 0,
        smoother_type: str = "conv",
        bi_ssm_d_model: int = 128,
        bi_ssm_d_state: int = 16,
        bi_ssm_d_conv: int = 4,
        bi_ssm_expand: int = 2,
        bi_ssm_dropout: float = 0.0,
        bi_lstm_hidden: int = 128,
        bi_lstm_dropout: float = 0.05,
        ss_head_type: str = "linear",
        ss_head_lstm_hidden: int = 256,
        ss_head_lstm_layers: int = 1,
        ss_head_use_lstm: bool = True,
        ss_head_use_gvp: bool = True,
        ss_head_gvp_vector_channels: int = 16,
        ss_head_gvp_hidden_dim: Optional[int] = None,
        ss_head_gvp_dropout: float = 0.05,
        ss_head_gvp_kernel_size: int = 5,
        ss_head_mlp_hidden_dim: Optional[int] = 512,
        attention_contact: Optional[Dict] = None,
        turn_task: Optional[Dict] = None,
    ):
        super().__init__()
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]

        self.num_classes = num_classes
        self.max_length = max_length
        self.esm_model_name = esm_model_name
        self.use_lora = use_lora
        self.use_dora = use_dora
        self.peft_method = peft_method
        self.use_crf = use_crf
        self.smoother_kernel_size = smoother_kernel_size
        self.smoother_type = smoother_type
        self.ss_head_type = str(ss_head_type).strip().lower()
        self.attention_contact_cfg = dict(attention_contact or {})
        self.turn_task_cfg = dict(turn_task or {})
        self.turn_task_enabled = bool(self.turn_task_cfg.get("enabled", False))

        # 1. fair-esm 加载 ESM2
        loader = _ESM2_LOADERS.get(esm_model_name)
        if loader is None:
            raise ValueError(
                f"未知 ESM2 模型: {esm_model_name}\n"
                f"支持: {list(_ESM2_LOADERS.keys())}"
            )
        self.esm_model, self.esm_alphabet = loader()
        self.esm_batch_converter = self.esm_alphabet.get_batch_converter()
        esm_hidden = self.esm_model.embed_dim
        self._num_layers = self.esm_model.num_layers
        self._attention_heads = self._infer_attention_heads(self.esm_model)

        # 2. LoRA/DoRA (PEFT)
        if use_lora:
            for param in self.esm_model.parameters():
                param.requires_grad = False
            resolved_use_dora = use_dora or (str(peft_method).lower() == "dora")
            lora_kwargs = dict(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none",
            )
            if "use_dora" in inspect.signature(LoraConfig.__init__).parameters:
                lora_kwargs["use_dora"] = resolved_use_dora
            elif resolved_use_dora:
                raise RuntimeError(
                    "当前 peft 版本不支持 DoRA，请升级 peft 后再使用 peft_method='dora'"
                )
            lora_config = LoraConfig(**lora_kwargs)
            self.esm_model = get_peft_model(self.esm_model, lora_config)
            self.esm_model.print_trainable_parameters()
            if resolved_use_dora:
                print("已启用 DoRA 适配器")
            else:
                print("已启用 LoRA 适配器")
        else:
            for param in self.esm_model.parameters():
                param.requires_grad = False

        # 3. SS Head
        self.ss_head = None
        if self.ss_head_type in {"advanced", "bilstm_gvp", "bilstm-gvp"}:
            self.ss_head = SSAdvancedHead(
                input_dim=esm_hidden,
                num_classes=num_classes,
                lstm_hidden=ss_head_lstm_hidden,
                lstm_layers=ss_head_lstm_layers,
                use_lstm=ss_head_use_lstm,
                dropout=dropout,
                use_gvp=ss_head_use_gvp,
                gvp_vector_channels=ss_head_gvp_vector_channels,
                gvp_hidden_dim=ss_head_gvp_hidden_dim,
                gvp_dropout=ss_head_gvp_dropout,
                gvp_kernel_size=ss_head_gvp_kernel_size,
                mlp_hidden_dim=ss_head_mlp_hidden_dim,
            )
            self.classifier = nn.Identity()
            print(
                "已启用高级 SS Head: BiLSTM"
                f"(hidden={ss_head_lstm_hidden}, layers={ss_head_lstm_layers}) "
                f"+ GVP-style(use={ss_head_use_gvp}) + MLP"
            )
        elif self.ss_head_type in {"linear", "mlp"}:
            if head_hidden_dim is not None and head_hidden_dim > 0:
                self.classifier = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(esm_hidden, head_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(head_hidden_dim, num_classes),
                )
            else:
                self.classifier = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(esm_hidden, num_classes),
                )
        else:
            raise ValueError(
                f"未知 ss_head_type={ss_head_type}，支持 ['linear', 'mlp', 'bilstm_gvp']"
            )

        # Optional turn heads share the production residue embeddings. Disabled by default,
        # so legacy configs and checkpoints retain the existing SS/Contact output contract.
        self.turn_heads = None
        if self.turn_task_enabled:
            self.turn_heads = TurnWindowHeads(
                input_dim=esm_hidden,
                hidden_dim=int(self.turn_task_cfg.get("hidden_dim", 512)),
                dropout=float(self.turn_task_cfg.get("dropout", dropout)),
                dssp8_aux_enabled=bool(self.turn_task_cfg.get("dssp8_aux_enabled", False)),
                classic_subtype_names=(self.turn_task_cfg.get("classic_subtype_names") if self.turn_task_cfg.get("classic_subtype_enabled", False) else None),
            )

        # 4. CRF（线性链，pytorch-crf）
        self.crf = None
        if use_crf:
            if not _HAS_TORCHCRF:
                raise ImportError(
                    "use_crf=True 需要安装 torchcrf: pip install pytorch-crf"
                )
            self.crf = TorchCRF(num_classes, batch_first=True)
            print(f"已启用 CRF 层 (num_tags={num_classes})")

        # 5. Smoother（Conv / Bi-SSM / BiLSTM，可选）
        # 注意: forward 中 ss_head 分支直接返回，不会经过 smoother。两者同时配置会让
        # smoother 参数被建出来、进入 optimizer，却永远收不到梯度，因此这里直接拒绝。
        self.smoother = None
        smoother_type_lower = str(smoother_type).lower()
        smoother_requested = (smoother_type_lower == "bi_lstm") or (smoother_kernel_size > 0)
        if self.ss_head is not None and smoother_requested:
            raise ValueError(
                f"ss_head_type={ss_head_type} 与 smoother 互斥: "
                f"smoother_type={smoother_type}, smoother_kernel_size={smoother_kernel_size}。"
                "advanced SS head 已内置序列上下文与局部 refinement，forward 不会执行 smoother。"
                "请将 smoother_type 设为 'conv' 且 smoother_kernel_size=0，"
                "或改用 ss_head_type='linear'/'mlp'。"
            )
        if smoother_type_lower == "bi_lstm":
            self.smoother = BiLSTMSmoother(
                num_classes=num_classes,
                hidden_size=bi_lstm_hidden,
                dropout=bi_lstm_dropout,
            )
            print(
                "已启用 BiLSTMSmoother (1层零初始化残差 BiLSTM) "
                f"hidden={bi_lstm_hidden}, dropout={bi_lstm_dropout}"
            )
        elif smoother_kernel_size > 0:
            if smoother_type_lower == "bi_ssm":
                self.smoother = BiSSMSmoother(
                    num_classes=num_classes,
                    d_model=bi_ssm_d_model,
                    d_state=bi_ssm_d_state,
                    d_conv=bi_ssm_d_conv,
                    expand=bi_ssm_expand,
                    dropout=bi_ssm_dropout,
                )
                print(
                    "已启用 BiSSMSmoother "
                    f"(d_model={bi_ssm_d_model}, d_state={bi_ssm_d_state}, d_conv={bi_ssm_d_conv})"
                )
            else:
                self.smoother = LocalSmoother(num_classes, kernel_size=smoother_kernel_size)
                print(
                    "已启用 LocalSmoother "
                    f"(kernel_size={smoother_kernel_size}, Zero-Init)"
                )

        # 6. Attention/Contact 分支（可选）
        ac = self.attention_contact_cfg
        self.attention_contact_enabled = bool(ac.get("enabled", False))
        self.contact_source = str(ac.get("source", "esm_attention")).strip().lower()
        self.contact_attention_include_rel_distance = bool(ac.get("include_rel_distance", False))
        if self.contact_attention_include_rel_distance and (
            not self.attention_contact_enabled
            or self.contact_source != "esm_attention"
            or bool(ac.get("probe_only", False))
        ):
            raise ValueError("include_rel_distance requires a learned esm_attention contact head")
        self.contact_probe_only = bool(ac.get("probe_only", False))
        self.contact_save_probe_artifacts = bool(ac.get("save_probe_artifacts", False))
        self.contact_layer_pooling_mode = str((ac.get("layer_pooling") or {}).get("mode", "last_k")).strip().lower()
        self.contact_layer_pooling_k = int((ac.get("layer_pooling") or {}).get("k", 8))
        self.contact_need_head_weights = bool(
            ac.get("need_head_weights", self.contact_source == "esm_attention")
        )
        self.contact_return_contacts = bool(
            ac.get("return_contacts", self.contact_source == "esm_return_contacts")
        )

        pair_head_cfg = ac.get("pair_head", {}) or {}
        self.contact_pair_head_type = str(pair_head_cfg.get("type", "res2d")).strip().lower()
        self.contact_pair_hidden = int(pair_head_cfg.get("channels", 64))
        self.contact_pair_blocks = int(pair_head_cfg.get("num_blocks", 6))
        self.contact_pair_dropout = float(pair_head_cfg.get("dropout", 0.0))
        self.contact_pair_embed_dim = int(ac.get("pair_embed_dim", 64))
        self.contact_pair_include_sep = bool(ac.get("include_relative_separation", True))

        self.contact_fusion_enabled = bool(ac.get("fusion_to_ss", False))
        self.contact_fusion_mode = str(ac.get("fusion_mode", "gated_sum")).strip().lower()
        self.contact_fusion_hidden = int(ac.get("fusion_channels", 128))
        self.contact_fusion_detach = bool(ac.get("detach_contact_features", False))
        self.contact_feedback_use_pair_state = bool(ac.get("feedback_use_pair_state", True))
        self.contact_feedback_dropout = float(ac.get("feedback_dropout", 0.05))
        self.contact_feedback_topk_ratio = ac.get("feedback_topk_ratio", None)
        self.contact_feedback_min_seq_sep = int(ac.get("feedback_min_seq_sep", 0) or 0)

        self.contact_pair_embed_proj = None
        self.contact_pair_proj = None
        self.contact_head = None
        self.contact_fusion_proj = None
        self.contact_fusion_gate = None
        self.contact_pair_to_node_feedback = None

        if self.attention_contact_enabled:
            if self.contact_source not in {"esm_attention", "esm_return_contacts", "embedding_pair"}:
                raise ValueError(
                    f"attention_contact.source={self.contact_source} 不支持，"
                    "仅支持 ['esm_attention', 'esm_return_contacts', 'embedding_pair']"
                )
            if self.contact_layer_pooling_mode not in {"last_k", "first_k", "all"}:
                raise ValueError(
                    f"attention_contact.layer_pooling.mode={self.contact_layer_pooling_mode} 不支持，"
                    "仅支持 ['last_k', 'first_k', 'all']"
                )
            if self.contact_pair_head_type not in {"res2d", "linear", "triangle_lite", "res2d_triangle"}:
                raise ValueError(
                    f"attention_contact.pair_head.type={self.contact_pair_head_type} 不支持，"
                    "仅支持 ['res2d', 'linear', 'triangle_lite', 'res2d_triangle']"
                )
            if self.contact_fusion_enabled and self.contact_fusion_mode not in {"gated_sum", "sum", "pair_to_node"}:
                raise ValueError(
                    f"attention_contact.fusion_mode={self.contact_fusion_mode} 不支持，"
                    "仅支持 ['gated_sum', 'sum', 'pair_to_node']"
                )

            if self.contact_source == "esm_attention":
                if self.contact_layer_pooling_mode == "last_k":
                    selected_layers = min(max(1, self.contact_layer_pooling_k), self._num_layers)
                elif self.contact_layer_pooling_mode == "first_k":
                    selected_layers = min(max(1, self.contact_layer_pooling_k), self._num_layers)
                else:
                    selected_layers = self._num_layers
                self.contact_attention_channels = selected_layers * self._attention_heads
                pair_in_channels = self.contact_attention_channels
            elif self.contact_source == "esm_return_contacts":
                self.contact_attention_channels = 1
                pair_in_channels = 1
            else:
                self.contact_attention_channels = 0
                self.contact_pair_embed_proj = nn.Sequential(
                    nn.LayerNorm(esm_hidden),
                    nn.Linear(esm_hidden, self.contact_pair_embed_dim),
                    nn.GELU(),
                )
                pair_in_channels = 4 * self.contact_pair_embed_dim
                if self.contact_pair_include_sep:
                    pair_in_channels += 1

            if not self.contact_probe_only:
                self.contact_pair_proj = nn.Conv2d(pair_in_channels, self.contact_pair_hidden, kernel_size=1, bias=False)
                if self.contact_attention_include_rel_distance:
                    # Keep all common initial weights and subsequent RNG draws matched to I02.
                    with torch.random.fork_rng(devices=[]):
                        widened = nn.Conv2d(
                            pair_in_channels + 1, self.contact_pair_hidden, kernel_size=1, bias=False
                        )
                    with torch.no_grad():
                        widened.weight[:, :pair_in_channels].copy_(self.contact_pair_proj.weight)
                        widened.weight[:, pair_in_channels:].zero_()
                    self.contact_pair_proj = widened
                if self.contact_pair_head_type == "linear":
                    self.contact_head = ContactLinearHead(self.contact_pair_hidden)
                else:
                    self.contact_head = ContactPairHead(
                        in_channels=self.contact_pair_hidden,
                        hidden_channels=self.contact_pair_hidden,
                        num_blocks=self.contact_pair_blocks,
                        block_type=self.contact_pair_head_type,
                        dropout=self.contact_pair_dropout,
                    )

            if self.contact_fusion_enabled:
                if self.contact_fusion_mode == "pair_to_node":
                    self.contact_pair_to_node_feedback = PairToNodeFeedback(
                        node_dim=esm_hidden,
                        pair_channels=self.contact_pair_hidden,
                        hidden_dim=self.contact_fusion_hidden,
                        dropout=self.contact_feedback_dropout,
                        use_pair_state=self.contact_feedback_use_pair_state,
                        topk_ratio=self.contact_feedback_topk_ratio,
                        min_seq_sep=self.contact_feedback_min_seq_sep,
                    )
                else:
                    self.contact_fusion_proj = nn.Sequential(
                        nn.Linear(2, self.contact_fusion_hidden),
                        nn.GELU(),
                        nn.Linear(self.contact_fusion_hidden, esm_hidden),
                    )
                    if self.contact_fusion_mode == "gated_sum":
                        self.contact_fusion_gate = nn.Sequential(
                            nn.Linear(2, self.contact_fusion_hidden),
                            nn.GELU(),
                            nn.Linear(self.contact_fusion_hidden, esm_hidden),
                            nn.Sigmoid(),
                        )

        self.register_buffer("_device_buf", torch.zeros(1))

    @property
    def device(self) -> torch.device:
        return self._device_buf.device

    def enable_gradient_checkpointing(self):
        """启用 ESM2 梯度检查点以节省显存。"""
        if self.use_lora:
            base = getattr(self.esm_model, "base_model", self.esm_model)
            core = getattr(base, "model", base)
        else:
            core = self.esm_model

        if hasattr(core, "gradient_checkpointing_enable"):
            core.gradient_checkpointing_enable()
            print("已启用 ESM2 梯度检查点")
        elif hasattr(core, "set_grad_checkpointing"):
            core.set_grad_checkpointing(True)
            print("已启用 ESM2 梯度检查点")
        else:
            print("警告: 当前 ESM2 版本不支持梯度检查点接口")

    def forward(
        self,
        sequences: List[str],
        max_length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            sequences: 蛋白质序列字符串列表
            max_length: 覆盖实例 max_length
        Returns:
            {'ss_logits': [B, L, C], 'ss_probs': [B, L, C]}
            当 use_crf=True 时，ss_logits 作为 CRF 的 emission scores，
            调用 model.crf(logits, tags, mask) 计算损失，
            调用 model.crf.decode(logits, mask) 进行 Viterbi 解码。
        """
        eff = max_length or self.max_length
        if eff is not None:
            sequences = [s[:eff] for s in sequences]

        batch_data = [(f"seq_{i}", seq) for i, seq in enumerate(sequences)]
        _, _, tokens = self.esm_batch_converter(batch_data)
        tokens = tokens.to(self.device)

        model_kwargs = {"repr_layers": [self._num_layers]}
        if self.attention_contact_enabled:
            model_kwargs["need_head_weights"] = bool(
                self.contact_need_head_weights or (self.contact_source == "esm_attention")
            )
            model_kwargs["return_contacts"] = bool(
                self.contact_return_contacts or (self.contact_source == "esm_return_contacts")
            )
        results = self.esm_model(tokens, **model_kwargs)
        embeddings = results["representations"][self._num_layers]
        # 去掉 <cls> (pos 0) 和 <eos> (last)
        embeddings = embeddings[:, 1:-1, :]
        seq_lengths = [min(len(seq), embeddings.shape[1]) for seq in sequences]
        node_mask = torch.zeros(
            embeddings.shape[0], embeddings.shape[1],
            dtype=torch.bool, device=embeddings.device,
        )
        for i, length in enumerate(seq_lengths):
            node_mask[i, :length] = True

        contact_logits = None
        contact_probs = None
        contact_pair_state = None
        if self.attention_contact_enabled:
            contact_logits, contact_probs, contact_pair_state = self._forward_contact_branch(
                results, embeddings, node_mask=node_mask
            )
            if self.contact_fusion_enabled and contact_logits is not None:
                embeddings = self._apply_contact_fusion(
                    embeddings, contact_logits, contact_pair_state, node_mask=node_mask
                )

        if self.ss_head is not None:
            logits = self.ss_head(embeddings)
        else:
            logits = self.classifier(embeddings)
            if self.smoother is not None:
                logits = self.smoother(logits)
        probs = F.softmax(logits, dim=-1)
        outputs = {"ss_logits": logits, "ss_probs": probs}
        if contact_logits is not None:
            outputs["contact_logits"] = contact_logits
            outputs["contact_probs"] = contact_probs
        if self.turn_heads is not None:
            outputs.update(self.turn_heads(embeddings))
        return outputs

    def _select_attention_layers(self, attn: torch.Tensor) -> torch.Tensor:
        """
        Args:
            attn: [B, layers, heads, T, T] (含特殊 token)
        Returns:
            [B, layers_sel, heads, L, L]
        """
        # 去掉 <cls>/<eos>
        attn = attn[..., 1:-1, 1:-1]
        num_layers = attn.shape[1]
        if self.contact_layer_pooling_mode == "last_k":
            k = min(max(1, self.contact_layer_pooling_k), num_layers)
            attn = attn[:, -k:, :, :, :]
        elif self.contact_layer_pooling_mode == "first_k":
            k = min(max(1, self.contact_layer_pooling_k), num_layers)
            attn = attn[:, :k, :, :, :]
        # 默认 all
        return attn

    def _extract_attention_pair_features(self, results: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "attentions" not in results:
            raise RuntimeError("ESM outputs 缺少 attentions；请启用 need_head_weights 或 return_contacts")
        attn = results["attentions"]  # [B, layers, heads, T, T]
        attn = self._select_attention_layers(attn)
        # [B, layers*heads, L, L]
        b, l, h, n, _ = attn.shape
        pair_feat = attn.reshape(b, l * h, n, n)
        pair_feat = 0.5 * (pair_feat + pair_feat.transpose(-1, -2))
        return pair_feat

    def _build_embedding_pair_features(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.contact_pair_embed_proj is None:
            raise RuntimeError("embedding_pair contact source 需要 contact_pair_embed_proj")
        z = self.contact_pair_embed_proj(embeddings)
        b, n, d = z.shape
        zi = z.unsqueeze(2).expand(b, n, n, d)
        zj = z.unsqueeze(1).expand(b, n, n, d)
        pair = torch.cat([zi, zj, zi * zj, torch.abs(zi - zj)], dim=-1)
        pair = pair.permute(0, 3, 1, 2).contiguous()
        if self.contact_pair_include_sep:
            pos = torch.arange(n, device=embeddings.device, dtype=embeddings.dtype)
            sep = torch.abs(pos[:, None] - pos[None, :]) / max(1, n - 1)
            sep = sep.view(1, 1, n, n).expand(b, 1, n, n)
            pair = torch.cat([pair, sep], dim=1)
        return pair

    @staticmethod
    def _attention_relative_distance(node_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Compute residue-pair separation using the true post-truncation length."""
        positions = torch.arange(node_mask.shape[1], device=node_mask.device)
        absolute_separation = (positions[:, None] - positions[None, :]).abs()
        scale = (node_mask.sum(dim=-1) - 1).clamp_min(1).view(-1, 1, 1)
        valid_pairs = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        relative = (absolute_separation.unsqueeze(0) / scale).masked_fill(~valid_pairs, 0.0)
        return relative.unsqueeze(1).to(dtype=dtype)

    def _forward_contact_branch(
        self,
        results: Dict[str, torch.Tensor],
        embeddings: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        eps = 1e-4
        if self.contact_source == "esm_return_contacts":
            if "contacts" not in results:
                raise RuntimeError("ESM outputs 缺少 contacts；请启用 return_contacts")
            builtin_probs = torch.nan_to_num(results["contacts"], nan=0.5, posinf=1.0 - eps, neginf=eps)
            builtin_probs = torch.clamp(builtin_probs, eps, 1.0 - eps)  # [B, L, L]
            builtin_probs = 0.5 * (builtin_probs + builtin_probs.transpose(-1, -2))
            if self.contact_probe_only:
                return torch.logit(builtin_probs), builtin_probs, None

            pair_feat = builtin_probs.unsqueeze(1)  # [B,1,L,L]
            pair_feat = self.contact_pair_proj(pair_feat)
            logits = self.contact_head(pair_feat)
            probs = torch.sigmoid(logits)
            return logits, probs, pair_feat

        if self.contact_source == "embedding_pair":
            pair_feat = self._build_embedding_pair_features(embeddings)
            pair_feat = torch.nan_to_num(pair_feat, nan=0.0, posinf=0.0, neginf=0.0)
            if self.contact_probe_only:
                z = self.contact_pair_embed_proj(embeddings)
                z = F.normalize(z, dim=-1)
                logits = torch.matmul(z, z.transpose(-1, -2))
                probs = torch.sigmoid(logits)
                return logits, probs, None

            pair_state = self.contact_pair_proj(pair_feat)
            logits = torch.nan_to_num(self.contact_head(pair_state), nan=0.0, posinf=20.0, neginf=-20.0)
            probs = torch.sigmoid(logits)
            return logits, probs, pair_state

        # source == esm_attention
        pair_feat = self._extract_attention_pair_features(results)
        pair_feat = torch.nan_to_num(pair_feat, nan=0.0, posinf=0.0, neginf=0.0)
        if self.contact_probe_only:
            probe_probs = torch.nan_to_num(pair_feat.mean(dim=1), nan=0.5, posinf=1.0 - eps, neginf=eps)
            probe_probs = torch.clamp(probe_probs, eps, 1.0 - eps)
            return torch.logit(probe_probs), probe_probs, None

        if self.contact_attention_include_rel_distance:
            if node_mask is None or node_mask.shape != (pair_feat.shape[0], pair_feat.shape[-1]):
                raise ValueError("valid residue mask must match the attention pair axes")
            distance = self._attention_relative_distance(node_mask, pair_feat.dtype)
            pair_feat = torch.cat((pair_feat, distance), dim=1)
        pair_feat = self.contact_pair_proj(pair_feat)
        logits = torch.nan_to_num(self.contact_head(pair_feat), nan=0.0, posinf=20.0, neginf=-20.0)
        probs = torch.sigmoid(logits)
        return logits, probs, pair_feat

    def _apply_contact_fusion(
        self,
        embeddings: torch.Tensor,
        contact_logits: torch.Tensor,
        pair_state: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.contact_fusion_detach:
            contact_logits = contact_logits.detach()
            if pair_state is not None:
                pair_state = pair_state.detach()
        if self.contact_fusion_mode == "pair_to_node":
            if self.contact_pair_to_node_feedback is None:
                raise RuntimeError("fusion_mode='pair_to_node' 但 contact_pair_to_node_feedback 未初始化")
            return self.contact_pair_to_node_feedback(embeddings, contact_logits, pair_state, node_mask=node_mask)

        probs = torch.sigmoid(contact_logits)  # [B, L, L]
        if node_mask is not None:
            valid = node_mask.to(dtype=probs.dtype)
            probs = probs * valid.unsqueeze(1) * valid.unsqueeze(2)
        if probs.shape[-1] == probs.shape[-2]:
            eye = torch.eye(probs.shape[-1], device=probs.device, dtype=torch.bool).unsqueeze(0)
            probs = probs.masked_fill(eye, 0.0)
            if self.contact_feedback_min_seq_sep > 0:
                idx = torch.arange(probs.shape[-1], device=probs.device)
                seq_sep = (idx.view(1, -1) - idx.view(-1, 1)).abs()
                probs = probs.masked_fill(seq_sep.unsqueeze(0) < self.contact_feedback_min_seq_sep, 0.0)
        if self.contact_feedback_topk_ratio not in {None, ""}:
            raw_topk = self.contact_feedback_topk_ratio
            topk = 0
            if isinstance(raw_topk, str):
                text = raw_topk.strip().upper()
                if text == "L":
                    topk = probs.shape[-1]
                elif text.startswith("L/"):
                    try:
                        topk = max(1, int(math.ceil(probs.shape[-1] / float(text.split("/", 1)[1]))))
                    except Exception:
                        topk = 0
                else:
                    try:
                        value = float(text)
                        if value > 0:
                            topk = max(1, int(math.ceil(probs.shape[-1] * value))) if value <= 1 else int(value)
                    except ValueError:
                        topk = 0
            else:
                try:
                    value = float(raw_topk)
                    if value > 0:
                        topk = max(1, int(math.ceil(probs.shape[-1] * value))) if value <= 1 else int(value)
                except (TypeError, ValueError):
                    topk = 0
            topk = min(probs.shape[-1], max(0, topk))
            if 0 < topk < probs.shape[-1]:
                top_values, top_indices = torch.topk(probs, k=topk, dim=-1)
                sparse_probs = torch.zeros_like(probs)
                probs = sparse_probs.scatter(-1, top_indices, top_values)
        if node_mask is not None:
            row_ctx = probs.sum(dim=-1) / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            col_ctx = probs.sum(dim=-2) / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            row_ctx = probs.mean(dim=-1)      # [B, L]
            col_ctx = probs.mean(dim=-2)      # [B, L]
        pair_ctx = torch.stack([row_ctx, col_ctx], dim=-1)  # [B, L, 2]

        delta = self.contact_fusion_proj(pair_ctx)
        if self.contact_fusion_gate is not None:
            gate = self.contact_fusion_gate(pair_ctx)
            return embeddings + gate * delta
        return embeddings + delta

    @torch.no_grad()
    def predict(
        self,
        sequences: List[str],
        return_probs: bool = False,
        return_contact: bool = False,
        return_contact_logits: bool = False,
    ) -> List[Dict]:
        """推理模式预测二级结构。use_crf=True 时使用 Viterbi 解码。"""
        self.eval()
        outputs = self.forward(sequences)
        ss_logits = outputs["ss_logits"]
        ss_probs = outputs["ss_probs"]
        contact_logits = outputs.get("contact_logits")
        contact_probs = outputs.get("contact_probs")

        if self.crf is not None:
            # Viterbi 解码：返回 List[List[int]]，长度对齐序列实际长度
            seq_lengths = [min(len(s), ss_logits.shape[1]) for s in sequences]
            mask = torch.zeros(
                ss_logits.shape[0], ss_logits.shape[1],
                dtype=torch.bool, device=self.device
            )
            for i, l in enumerate(seq_lengths):
                mask[i, :l] = True
            decoded = self.crf.decode(ss_logits, mask=mask)
            labels = get_label_names(self.num_classes)
            results = []
            for i, seq in enumerate(sequences):
                L = seq_lengths[i]
                classes = decoded[i][:L]
                ss_string = "".join(labels[c] for c in classes)
                result = {
                    "sequence": seq[:L],
                    "ss_pred": ss_string,
                    "ss_classes": classes,
                }
                if return_probs:
                    result["ss_probs"] = ss_probs[i, :L].cpu().numpy()
                if (return_contact or return_contact_logits) and contact_probs is not None:
                    result["contact_probs"] = contact_probs[i, :L, :L].cpu().numpy()
                    if return_contact_logits and contact_logits is not None:
                        result["contact_logits"] = contact_logits[i, :L, :L].cpu().numpy()
                results.append(result)
            return results

        ss_classes = ss_logits.argmax(dim=-1)
        labels = get_label_names(self.num_classes)
        results = []
        for i, seq in enumerate(sequences):
            L = min(len(seq), ss_classes.shape[1])
            classes = ss_classes[i, :L].cpu().tolist()
            ss_string = "".join(labels[c] for c in classes)
            result = {
                "sequence": seq[:L],
                "ss_pred": ss_string,
                "ss_classes": classes,
            }
            if return_probs:
                result["ss_probs"] = ss_probs[i, :L].cpu().numpy()
            if (return_contact or return_contact_logits) and contact_probs is not None:
                result["contact_probs"] = contact_probs[i, :L, :L].cpu().numpy()
                if return_contact_logits and contact_logits is not None:
                    result["contact_logits"] = contact_logits[i, :L, :L].cpu().numpy()
            results.append(result)
        return results

    def get_num_params(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def get_trainable_state_dict(self) -> dict:
        """返回可训练参数及其同模块 buffer 的 state_dict。"""
        trainable_names = {name for name, p in self.named_parameters() if p.requires_grad}
        trainable_modules = {
            name.rsplit(".", 1)[0]
            for name in trainable_names
            if "." in name
        }
        state = self.state_dict()
        filtered = {}
        for key, value in state.items():
            if key in trainable_names:
                filtered[key] = value
                continue
            for module_name in trainable_modules:
                if key.startswith(module_name + "."):
                    filtered[key] = value
                    break
        return filtered

    def get_inference_state_dict(self) -> dict:
        """返回推理所需 state_dict：LoRA + classifier + smoother（不含 ESM base）。
        当 freeze_non_smoother 时保存 checkpoint 用此方法，便于评估时一次性加载。"""
        sd = self.state_dict()
        return {
            k: v for k, v in sd.items()
            if ("lora_" in k)
            or k.startswith("classifier.")
            or k.startswith("ss_head.")
            or k.startswith("smoother.")
            or k.startswith("crf.")
            or k.startswith("contact_")
        }

    def load_trainable_state_dict(self, state_dict: dict):
        """加载可训练参数，冻结参数保持预训练值。"""
        current = self.state_dict()
        filtered = {
            k: v for k, v in state_dict.items()
            if (k in current) and (current[k].shape == v.shape)
        }
        current.update(filtered)
        self.load_state_dict(current)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str,
        device: torch.device = torch.device("cpu"),
    ) -> "SSPredictionModel":
        """从 checkpoint 目录加载（需含 config.yaml + best_model.pt）。"""
        import yaml
        from pathlib import Path

        ckpt_dir = Path(checkpoint_dir)
        config_path = ckpt_dir / "config.yaml"
        ckpt_path = ckpt_dir / "best_model.pt"

        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {ckpt_path}")

        with open(config_path) as f:
            config = yaml.safe_load(f)

        mc = config.get("model", {})
        lc = config.get("lora", {})

        model = cls(
            esm_model_name=mc.get("esm_model_name", "esm2_t36_3B_UR50D"),
            num_classes=mc.get("num_classes", 8),
            max_length=mc.get("max_length", 1024),
            dropout=mc.get("dropout", 0.1),
            use_lora=lc.get("enabled", True),
            use_dora=lc.get("use_dora", False),
            peft_method=lc.get("peft_method", "lora"),
            lora_r=lc.get("r", 8),
            lora_alpha=lc.get("alpha", 16),
            lora_dropout=lc.get("dropout", 0.05),
            lora_target_modules=lc.get("target_modules", ["q_proj", "v_proj"]),
            head_hidden_dim=mc.get("head_hidden_dim", None),
            use_crf=mc.get("use_crf", False),
            smoother_kernel_size=mc.get("smoother_kernel_size", 0),
            smoother_type=mc.get("smoother_type", "conv"),
            bi_ssm_d_model=mc.get("bi_ssm_d_model", 128),
            bi_ssm_d_state=mc.get("bi_ssm_d_state", 16),
            bi_ssm_d_conv=mc.get("bi_ssm_d_conv", 4),
            bi_ssm_expand=mc.get("bi_ssm_expand", 2),
            bi_ssm_dropout=mc.get("bi_ssm_dropout", 0.0),
            bi_lstm_hidden=mc.get("bi_lstm_hidden", 128),
            bi_lstm_dropout=mc.get("bi_lstm_dropout", 0.05),
            ss_head_type=mc.get("ss_head_type", "linear"),
            ss_head_lstm_hidden=mc.get("ss_head_lstm_hidden", 256),
            ss_head_lstm_layers=mc.get("ss_head_lstm_layers", 1),
            ss_head_use_lstm=mc.get("ss_head_use_lstm", True),
            ss_head_use_gvp=mc.get("ss_head_use_gvp", True),
            ss_head_gvp_vector_channels=mc.get("ss_head_gvp_vector_channels", 16),
            ss_head_gvp_hidden_dim=mc.get("ss_head_gvp_hidden_dim", None),
            ss_head_gvp_dropout=mc.get("ss_head_gvp_dropout", 0.05),
            ss_head_gvp_kernel_size=mc.get("ss_head_gvp_kernel_size", 5),
            ss_head_mlp_hidden_dim=mc.get("ss_head_mlp_hidden_dim", mc.get("head_hidden_dim", 512)),
            attention_contact=config.get("attention_contact", {}),
        )

        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt

        model.load_trainable_state_dict(state_dict)
        model = model.to(device)
        print(f"已加载模型 (可训练参数: {model.get_num_params():,})")
        return model
