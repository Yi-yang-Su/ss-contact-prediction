from typing import Dict
import math
import torch
from torch import nn
from torch.nn import functional as F

TURN_TYPE_NAMES = ("AD","Pd","Pa","ad","AB1","AZ","AB2","pD","AG","BcisP","dD","PcisD","dN","Dd","PcisP","cisDA","pG","cisDP","Other")
IGNORE_INDEX = -100
GEOMETRY_ANGLE_PAIR_COUNT = 11
GEOMETRY_DISTANCE_INDEX = 16
GEOMETRY_TARGET_DIM = 23
GEOMETRY_SCHEMA_VERSION = 2
CIS_BOND_COUNT = 3
TURN_GEOMETRY_LOGIT_THRESHOLD = 0.0

class TurnWindowHeads(nn.Module):
    """Window-level beta-turn presence, subtype, local geometry and H-bond heads."""
    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.1, dssp8_aux_enabled: bool = False, classic_subtype_names=None):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.encoder = nn.Sequential(nn.LayerNorm(input_dim * 4), nn.Linear(input_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.presence = nn.Linear(hidden_dim, 2)
        self.subtype = nn.Linear(hidden_dim, len(TURN_TYPE_NAMES))
        self.geometry = nn.Linear(hidden_dim, GEOMETRY_TARGET_DIM)
        self.hbond = nn.Linear(hidden_dim, 1)
        self.cis = nn.Linear(hidden_dim, CIS_BOND_COUNT)
        self.dssp8_aux_enabled = bool(dssp8_aux_enabled)
        self.dssp8_aux = nn.Linear(input_dim, 8) if self.dssp8_aux_enabled else None
        self.classic_subtype_names = tuple(classic_subtype_names or ())
        if len(set(self.classic_subtype_names)) != len(self.classic_subtype_names) or any(not str(x).strip() for x in self.classic_subtype_names):
            raise ValueError("classic_subtype_names must be unique non-empty labels")
        self.classic_subtype = nn.Linear(hidden_dim, len(self.classic_subtype_names)) if self.classic_subtype_names else None

    def forward(self, residue_embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:
        if residue_embeddings.ndim != 3:
            raise ValueError("residue_embeddings must be [B,L,H]")
        b, length, _ = residue_embeddings.shape
        dssp8_logits = self.dssp8_aux(residue_embeddings) if self.dssp8_aux is not None else None
        if length < 4:
            result = {"turn_presence_logits": residue_embeddings.new_empty((b,0,2)), "turn_type_logits": residue_embeddings.new_empty((b,0,len(TURN_TYPE_NAMES))), "turn_geometry": residue_embeddings.new_empty((b,0,GEOMETRY_TARGET_DIM)), "turn_hbond_logits": residue_embeddings.new_empty((b,0)), "turn_cis_logits": residue_embeddings.new_empty((b,0,CIS_BOND_COUNT))}
            if dssp8_logits is not None: result["dssp8_aux_logits"] = dssp8_logits
            if self.classic_subtype is not None: result["turn_classic_type_logits"] = residue_embeddings.new_empty((b,0,len(self.classic_subtype_names)))
            return result
        windows = torch.cat([residue_embeddings[:,k:length-3+k,:] for k in range(4)], dim=-1)
        h = self.encoder(windows)
        result = {"turn_presence_logits":self.presence(h), "turn_type_logits":self.subtype(h), "turn_geometry":self.geometry(h), "turn_hbond_logits":self.hbond(h).squeeze(-1), "turn_cis_logits":self.cis(h)}
        if dssp8_logits is not None: result["dssp8_aux_logits"] = dssp8_logits
        if self.classic_subtype is not None: result["turn_classic_type_logits"] = self.classic_subtype(h)
        return result

def _zero_loss(anchor):
    # Keep autograd connected without reducing masked values in low precision.
    return anchor[:0].sum()


def _masked_mean(values, mask, anchor):
    return values[mask].mean() if bool(mask.any()) else _zero_loss(anchor)


def encode_periodic_angle(angle_deg):
    """Encode an angle as sin/cos so the -180/180 boundary is continuous."""
    radians = math.radians(float(angle_deg))
    return math.sin(radians), math.cos(radians)


def periodic_angle_loss(prediction, target, pair_mask):
    """Mean circular loss 1-cos(delta) over valid [...,2] angle pairs."""
    if prediction.shape != target.shape or prediction.shape[-1] != 2:
        raise ValueError("periodic angle tensors must have matching [...,2] shapes")
    if pair_mask.shape != prediction.shape[:-1]:
        raise ValueError("periodic angle mask must match the angle-pair shape")
    valid = pair_mask.bool()
    if not bool(valid.any()):
        return _zero_loss(prediction)
    pred, truth = prediction[valid], target[valid]
    eps = max(1e-8, torch.finfo(pred.dtype).tiny)
    if pred.dtype in (torch.float16, torch.bfloat16):
        pred, truth = pred.float(), truth.float()
    pred_unit = F.normalize(pred, dim=-1, eps=eps)
    target_unit = F.normalize(truth, dim=-1, eps=eps)
    return (1.0 - (pred_unit * target_unit).sum(dim=-1).clamp(-1.0, 1.0)).mean()


def periodic_angle_error_degrees(prediction, target):
    """Absolute wrapped angular error in degrees for sin/cos vectors."""
    if prediction.shape != target.shape or prediction.shape[-1] != 2:
        raise ValueError("periodic angle tensors must have matching [...,2] shapes")
    pred_unit = F.normalize(prediction, dim=-1, eps=1e-8)
    target_unit = F.normalize(target, dim=-1, eps=1e-8)
    pred_rad = torch.atan2(pred_unit[..., 0], pred_unit[..., 1])
    target_rad = torch.atan2(target_unit[..., 0], target_unit[..., 1])
    delta = pred_rad - target_rad
    return torch.atan2(torch.sin(delta), torch.cos(delta)).abs() * (180.0 / math.pi)


def compute_turn_multitask_loss(outputs, targets, weights=None):
    """TaREDACTED_CREDENTIAL losses; angle channels use circular rather than linear geometry."""
    weights = dict(weights or {})
    p = targets['turn_presence_labels'].long()
    t = targets['turn_type_labels'].long()
    g = targets['turn_geometry_targets'].to(outputs['turn_geometry'].dtype)
    gm = targets['turn_geometry_mask'].bool()
    hb = targets['turn_hbond_targets'].to(outputs['turn_hbond_logits'].dtype)
    hbm = targets['turn_hbond_mask'].bool()
    cis = targets['turn_cis_targets'].to(outputs['turn_cis_logits'].dtype)
    cism = targets['turn_cis_mask'].bool()
    pl = outputs['turn_presence_logits']
    tl = outputs['turn_type_logits']
    gp = outputs['turn_geometry']
    hl = outputs['turn_hbond_logits']
    cl = outputs['turn_cis_logits']
    if pl.shape[:2] != p.shape or tl.shape[:2] != t.shape or gp.shape != g.shape or gm.shape != gp.shape or hl.shape != hb.shape or hbm.shape != hl.shape or cl.shape != cis.shape or cism.shape != cl.shape:
        raise ValueError('turn outputs, labels and masks have incompatible shapes')

    pv = F.cross_entropy(pl.reshape(-1, 2), p.clamp_min(0).reshape(-1), reduction='none').reshape_as(p)
    tv = F.cross_entropy(tl.reshape(-1, tl.shape[-1]), t.clamp_min(0).reshape(-1), reduction='none').reshape_as(t)
    presence_loss = _masked_mean(pv, p != IGNORE_INDEX, pl)
    subtype_loss = _masked_mean(tv, (p == 1) & (t != IGNORE_INDEX), tl)

    prefix = gp.shape[:-1]
    phi_pred = gp[..., :16].reshape(*prefix, 8, 2)
    phi_target = g[..., :16].reshape(*prefix, 8, 2)
    phi_mask = gm[..., :16].reshape(*prefix, 8, 2).all(dim=-1)
    omega_pred = gp[..., 17:23].reshape(*prefix, 3, 2)
    omega_target = g[..., 17:23].reshape(*prefix, 3, 2)
    omega_mask = gm[..., 17:23].reshape(*prefix, 3, 2).all(dim=-1)
    angle_loss = periodic_angle_loss(
        torch.cat((phi_pred, omega_pred), dim=-2),
        torch.cat((phi_target, omega_target), dim=-2),
        torch.cat((phi_mask, omega_mask), dim=-1),
    )
    distance_loss = _masked_mean(
        F.smooth_l1_loss(gp[..., GEOMETRY_DISTANCE_INDEX], g[..., GEOMETRY_DISTANCE_INDEX], reduction='none'),
        gm[..., GEOMETRY_DISTANCE_INDEX], gp[..., GEOMETRY_DISTANCE_INDEX],
    )
    geometry_loss = angle_loss + distance_loss
    hbond_loss = _masked_mean(F.binary_cross_entropy_with_logits(hl, hb, reduction='none'), hbm, hl)
    cis_loss = _masked_mean(F.binary_cross_entropy_with_logits(cl, cis, reduction='none'), cism, cl)
    dssp8_loss = _zero_loss(pl)
    dssp8_logits = outputs.get('dssp8_aux_logits')
    dssp8_labels = targets.get('dssp8_labels')
    if dssp8_logits is not None or dssp8_labels is not None:
        if dssp8_logits is None or dssp8_labels is None:
            raise ValueError('DSSP8 auxiliary logits and labels must be provided together')
        dssp8_labels = dssp8_labels.long()
        if dssp8_logits.shape[:-1] != dssp8_labels.shape or dssp8_logits.shape[-1] != 8:
            raise ValueError('DSSP8 auxiliary logits/labels have incompatible shapes')
        valid8 = dssp8_labels != IGNORE_INDEX
        if bool(valid8.any()):
            dssp8_loss = F.cross_entropy(dssp8_logits[valid8], dssp8_labels[valid8])
        else:
            dssp8_loss = _zero_loss(dssp8_logits)
    classic_loss = _zero_loss(pl)
    classic_logits = outputs.get('turn_classic_type_logits')
    classic_labels = targets.get('turn_classic_type_labels')
    if classic_logits is not None or classic_labels is not None:
        if classic_logits is None or classic_labels is None:
            raise ValueError('classic subtype logits and labels must be provided together')
        classic_labels = classic_labels.long()
        if classic_logits.shape[:-1] != classic_labels.shape or classic_logits.shape[-1] <= 0:
            raise ValueError('classic subtype logits/labels have incompatible shapes')
        valid_classic = classic_labels != IGNORE_INDEX
        if bool(valid_classic.any()): classic_loss = F.cross_entropy(classic_logits[valid_classic], classic_labels[valid_classic])
        else: classic_loss = _zero_loss(classic_logits)
    parts = {
        'turn_classic_type_loss': classic_loss,
        'turn_classic_type_support': (classic_labels != IGNORE_INDEX).sum() if classic_labels is not None else torch.zeros((), dtype=torch.long, device=pl.device),
        'dssp8_aux_loss': dssp8_loss,
        'dssp8_aux_support': (dssp8_labels != IGNORE_INDEX).sum() if dssp8_labels is not None else torch.zeros((), dtype=torch.long, device=pl.device),
        'turn_presence_loss': presence_loss,
        'turn_subtype_loss': subtype_loss,
        'turn_geometry_loss': geometry_loss,
        'turn_geometry_angle_component': angle_loss,
        'turn_geometry_distance_component': distance_loss,
        'turn_hbond_loss': hbond_loss,
        'turn_cis_loss': cis_loss,
    }
    total = (
        float(weights.get('classic_subtype', 0.0)) * classic_loss
        + float(weights.get('dssp8_aux', 0.0)) * dssp8_loss
        + float(weights.get('presence', 1.0)) * presence_loss
        + float(weights.get('subtype', 1.0)) * subtype_loss
        + float(weights.get('geometry', 1.0)) * geometry_loss
        + float(weights.get('hbond', 1.0)) * hbond_loss
        + float(weights.get('cis', 1.0)) * cis_loss
    )
    return total, parts

def summarize_confusion_matrix(confusion):
    """Summarize an integer confusion matrix without inventing values for undefined metrics."""
    if torch.is_tensor(confusion):
        matrix = confusion.detach().cpu().tolist()
    else:
        matrix = confusion
    n_classes = len(matrix)
    if any(len(row) != n_classes for row in matrix):
        raise ValueError("confusion matrix must be square")
    if any(int(value) < 0 for row in matrix for value in row):
        raise ValueError("confusion matrix counts cannot be negative")
    matrix = [[int(value) for value in row] for row in matrix]
    precision, recall, f1 = [], [], []
    support_true, support_predicted, class_metrics = [], [], []
    for i in range(n_classes):
        tp = matrix[i][i]
        true_n = sum(matrix[i])
        pred_n = sum(matrix[j][i] for j in range(n_classes))
        fp = pred_n - tp
        fn = true_n - tp
        p = tp / pred_n if pred_n else None
        r = tp / true_n if true_n else None
        f = (2 * tp / (2 * tp + fp + fn)) if (true_n + pred_n) else None
        precision.append(p)
        recall.append(r)
        f1.append(f)
        support_true.append(true_n)
        support_predicted.append(pred_n)
        class_metrics.append({
            "class_index": i, "tp": tp, "fp": fp, "fn": fn,
            "support_true": true_n, "support_predicted": pred_n,
            "precision": p, "recall": r, "f1": f,
        })
    macro_values = [f1[i] for i in range(n_classes)
                    if support_true[i] > 0 and f1[i] is not None]
    return {
        "confusion_matrix": matrix,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support_true": support_true,
        "support_predicted": support_predicted,
        "class_metrics": class_metrics,
        "undefined_precision_class_count": sum(x is None for x in precision),
        "undefined_recall_class_count": sum(x is None for x in recall),
        "undefined_f1_class_count": sum(x is None for x in f1),
        "macro_f1_present_classes": (
            sum(macro_values) / len(macro_values) if macro_values else None
        ),
        "n": sum(sum(row) for row in matrix),
    }


def confusion_metrics(pred_logits, labels, n_classes):
    truth = labels.reshape(-1)
    pred = pred_logits.argmax(-1).reshape(-1)
    valid = truth != IGNORE_INDEX
    if bool(valid.any()):
        cm = torch.bincount(
            (truth[valid] * n_classes + pred[valid]).long(),
            minlength=n_classes * n_classes,
        ).reshape(n_classes, n_classes)
    else:
        cm = torch.zeros((n_classes, n_classes), dtype=torch.long, device=pred_logits.device)
    return summarize_confusion_matrix(cm)
