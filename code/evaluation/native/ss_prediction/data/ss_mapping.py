"""
Secondary-structure label mapping helpers.

This module centralizes reduced-state mappings so dataset loading,
training, evaluation, and migration scripts always use the same rules.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

SS8_LABELS = ["H", "E", "T", "S", "G", "B", "I", "C"]
SS5_LABELS = ["H", "E", "G", "T", "C"]
SS3_LABELS = ["H", "E", "C"]

# Mapping A (canonical DSSP Q3 fold):
# H/G/I -> H(0), E/B -> E(1), T/S/C -> C(2)
SS8_TO_SS3_CANONICAL: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 2,
    4: 0,
    5: 1,
    6: 0,
    7: 2,
}

# Mapping B (strict-coil variant):
# keep H/E; map all non-H/E (including G/B/I) to C.
SS8_TO_SS3_GBI_TO_C: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 2,
    4: 2,
    5: 2,
    6: 2,
    7: 2,
}

SS3_MAPPING_TABLES: Dict[str, Dict[int, int]] = {
    "canonical": SS8_TO_SS3_CANONICAL,
    "gbi_to_c": SS8_TO_SS3_GBI_TO_C,
}

SS3_MAPPING_DESCRIPTIONS: Dict[str, str] = {
    "canonical": "H/G/I->H, E/B->E, T/S/C->C",
    "gbi_to_c": "H->H, E->E, all others (T/S/G/B/I/C)->C",
}

# Five-state reduction used in this repository:
# H/I -> H, E/B -> E, G -> G, T/S -> T, C -> C
SS8_TO_SS5_HEGTC: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 3,
    3: 3,
    4: 2,
    5: 1,
    6: 0,
    7: 4,
}

SS5_MAPPING_TABLES: Dict[str, Dict[int, int]] = {
    "hegtc": SS8_TO_SS5_HEGTC,
}

SS5_MAPPING_DESCRIPTIONS: Dict[str, str] = {
    "hegtc": "H/I->H, E/B->E, G->G, T/S->T, C->C",
}

# Canonical Q5 -> Q3 reduction induced by the HEGTC label space:
# H -> H, E -> E, G -> H, T -> C, C -> C
SS5_TO_SS3_CANONICAL: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 0,
    3: 2,
    4: 2,
}

SS5_TO_SS3_MAPPING_TABLES: Dict[str, Dict[int, int]] = {
    "canonical": SS5_TO_SS3_CANONICAL,
}

# Groups are ordered by SS5_LABELS and are used when reducing a pretrained
# SS8 classifier head into SS5 rows.
SS8_TO_SS5_GROUPS: List[List[int]] = [
    [0, 6],  # H <- H, I
    [1, 5],  # E <- E, B
    [4],     # G <- G
    [2, 3],  # T <- T, S
    [7],     # C <- C
]

LABELS_BY_NUM_CLASSES = {
    3: SS3_LABELS,
    5: SS5_LABELS,
    8: SS8_LABELS,
}


def get_ss8_to_ss3_mapping(mapping_version: str = "canonical") -> Dict[int, int]:
    key = str(mapping_version).strip().lower()
    if key not in SS3_MAPPING_TABLES:
        raise ValueError(
            f"未知 ss3 映射版本: {mapping_version}. "
            f"支持: {list(SS3_MAPPING_TABLES.keys())}"
        )
    return SS3_MAPPING_TABLES[key]


def get_ss8_to_ss5_mapping(mapping_version: str = "hegtc") -> Dict[int, int]:
    key = str(mapping_version).strip().lower()
    if key not in SS5_MAPPING_TABLES:
        raise ValueError(
            f"未知 ss5 映射版本: {mapping_version}. "
            f"支持: {list(SS5_MAPPING_TABLES.keys())}"
        )
    return SS5_MAPPING_TABLES[key]


def get_ss5_to_ss3_mapping(mapping_version: str = "canonical") -> Dict[int, int]:
    key = str(mapping_version).strip().lower()
    if key not in SS5_TO_SS3_MAPPING_TABLES:
        raise ValueError(
            f"未知 ss5->ss3 映射版本: {mapping_version}. "
            f"支持: {list(SS5_TO_SS3_MAPPING_TABLES.keys())}"
        )
    return SS5_TO_SS3_MAPPING_TABLES[key]


def get_mapping_description(mapping_version: str = "canonical") -> str:
    key = str(mapping_version).strip().lower()
    if key not in SS3_MAPPING_DESCRIPTIONS:
        return "unknown"
    return SS3_MAPPING_DESCRIPTIONS[key]


def get_ss5_mapping_description(mapping_version: str = "hegtc") -> str:
    key = str(mapping_version).strip().lower()
    if key not in SS5_MAPPING_DESCRIPTIONS:
        return "unknown"
    return SS5_MAPPING_DESCRIPTIONS[key]


def get_label_names(num_classes: int) -> List[str]:
    if num_classes not in LABELS_BY_NUM_CLASSES:
        raise ValueError(
            f"不支持的二级结构类别数: {num_classes}. "
            f"支持: {sorted(LABELS_BY_NUM_CLASSES.keys())}"
        )
    return LABELS_BY_NUM_CLASSES[num_classes]


def map_ss8_to_ss3_array(ss8: np.ndarray, mapping_version: str = "canonical") -> np.ndarray:
    mapping = get_ss8_to_ss3_mapping(mapping_version)
    lut = np.array([mapping[i] for i in range(8)], dtype=np.int64)
    ss8 = np.asarray(ss8, dtype=np.int64)
    if np.any((ss8 < 0) | (ss8 > 7)):
        raise ValueError("ss8 标签超出 [0,7]，无法映射到 ss3")
    return lut[ss8]


def map_ss8_to_ss5_array(ss8: np.ndarray, mapping_version: str = "hegtc") -> np.ndarray:
    mapping = get_ss8_to_ss5_mapping(mapping_version)
    lut = np.array([mapping[i] for i in range(8)], dtype=np.int64)
    ss8 = np.asarray(ss8, dtype=np.int64)
    if np.any((ss8 < 0) | (ss8 > 7)):
        raise ValueError("ss8 标签超出 [0,7]，无法映射到 ss5")
    return lut[ss8]


def map_ss5_to_ss3_array(ss5: np.ndarray, mapping_version: str = "canonical") -> np.ndarray:
    mapping = get_ss5_to_ss3_mapping(mapping_version)
    lut = np.array([mapping[i] for i in range(5)], dtype=np.int64)
    ss5 = np.asarray(ss5, dtype=np.int64)
    if np.any((ss5 < 0) | (ss5 > 4)):
        raise ValueError("ss5 标签超出 [0,4]，无法映射到 ss3")
    return lut[ss5]
