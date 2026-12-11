"""
二级结构预测数据集

从 HDF5 文件加载序列和 SS 标签, 用于训练/验证/测试。
"""

import h5py
import hashlib
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Sampler
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ss_prediction.data.turn_sidecar import collate_turn_targets, collate_dssp8_targets
from ss_prediction.data.indexed_turn_targets import open_target_sidecar
from ss_prediction.data.ss_mapping import (
    SS8_LABELS,
    SS5_LABELS,
    SS3_LABELS,
    get_ss8_to_ss3_mapping,
    get_ss8_to_ss5_mapping,
)



def _read_frozen_split(binding, data_dir, total_size):
    """Validate membership and row identity before selecting any split."""
    path = data_dir / binding["path"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != binding["sha256"]:
        raise ValueError("split manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest.get("schema_version") != 1 or type(manifest.get("test_sealed")) is not bool:
        raise ValueError("invalid split manifest format")
    for name in ("metadata.h5", "sequences.h5"):
        digest = hashlib.sha256()
        with (data_dir / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != manifest["dataset_sha256"][name]:
            raise ValueError(f"split manifest dataset mismatch: {name}")
    groups = manifest["splits"]
    if set(groups) != {"train", "val", "test"}:
        raise ValueError("split manifest must specify train, val and test")
    seen = set()
    for indices in groups.values():
        if not isinstance(indices, list):
            raise ValueError("split membership must be a list of row indices")
        for index in indices:
            if type(index) is not int or not 0 <= index < total_size or index in seen:
                raise ValueError(f"invalid or repeated split index: {index}")
            seen.add(index)
    if manifest["test_sealed"] and groups["test"]:
        raise ValueError("sealed manifest contains test rows")
    return manifest


class PairBudgetBatchSampler(Sampler[List[int]]):
    """Length-aware batches constrained by ``batch_size * max_length**2``.

    Contact heads materialize L×L pair states, so fixed-size batches fail only
    when several unusually long proteins land together.  Sorting by length and
    packing to a fixed pair-state budget keeps those cases safe while allowing
    larger batches for ordinary proteins.
    """

    def __init__(self, lengths: List[int], pair_budget: int, max_batch_size: int, seed: int):
        if pair_budget <= 0 or max_batch_size <= 0:
            raise ValueError("pair_budget and max_batch_size must be positive")
        self.lengths = [max(1, int(x)) for x in lengths]
        self.pair_budget = int(pair_budget)
        self.max_batch_size = int(max_batch_size)
        self.seed = int(seed)
        self.iteration = 0
        self._sorted_order = sorted(range(len(self.lengths)), key=lambda index: self.lengths[index])
        self._num_batches = len(self._pack(self._sorted_order))

    def _pack(self, order: List[int]) -> List[List[int]]:
        batches: List[List[int]] = []
        current: List[int] = []
        current_max = 0
        for index in order:
            length = self.lengths[index]
            candidate_size = len(current) + 1
            candidate_max = max(current_max, length)
            cost = candidate_size * candidate_max * candidate_max
            if current and (candidate_size > self.max_batch_size or cost > self.pair_budget):
                batches.append(current)
                current, current_max = [], 0
            current.append(index)
            current_max = max(current_max, length)
        if current:
            batches.append(current)
        return batches

    def __iter__(self):
        # Length sorting makes the memory bound useful.  Shuffling complete
        # batches preserves that bound and keeps the batch count deterministic.
        rng = np.random.RandomState(self.seed + self.iteration)
        self.iteration += 1
        batches = self._pack(self._sorted_order)
        rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return self._num_batches


class SSDataset(Dataset):
    """
    二级结构预测数据集

    从 HDF5 文件加载:
    - sequences.h5: 蛋白质序列
    - constraints.h5: 包含 ss_labels_8_padded / ss_labels_3_padded

    支持:
    - 8 类 / 5 类 / 3 类 SS 标签
    - 序列长度过滤
    - 训练/验证分割
    """

    def __init__(
        self,
        data_dir: str,
        num_classes: int = 8,
        max_length: int = 512,
        min_length: int = 30,
        split: str = "train",
        val_ratio: float = 0.1,
        test_ratio: float = 0.05,
        seed: int = 42,
        ss5_mapping: str = "hegtc",
        ss3_source: str = "q8_mapped",
        ss3_mapping: str = "canonical",
        use_persistent_hdf5: bool = True,
        load_structures: bool = False,
        structure_source: str = "structures_padded",
        turn_sidecar_path: Optional[str] = None,
        dssp8_sidecar_path: Optional[str] = None,
        classic_subtype_names: Optional[List[str]] = None,
        allow_missing_sidecar_ids: bool = False,
        split_manifest: Optional[dict] = None,
    ):
        """
        Args:
            data_dir: HDF5 数据目录 (包含 sequences.h5, constraints.h5)
            num_classes: SS 类别数 (3 / 5 / 8)
            max_length: 最大序列长度
            min_length: 最小序列长度
            split: 数据集分割 ("train", "val", "test")
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            seed: 随机种子 (用于分割)
            ss3_source:
                当 num_classes=3 时的标签来源策略:
                - "q8_mapped": 优先读取 ss_labels_8_padded 并在线映射到 3 类（推荐）
                - "q3_direct": 优先直接读取 ss_labels_3_padded
            ss3_mapping:
                当 num_classes=3 且使用 q8_mapped 时的映射版本:
                - "canonical": H/G/I->H, E/B->E, T/S/C->C
                - "gbi_to_c": H/E 保留，其余并入 C
        """
        self.data_dir = Path(data_dir)
        self.num_classes = num_classes
        if self.num_classes not in {3, 5, 8}:
            raise ValueError(f"不支持的 num_classes={num_classes}，仅支持 3 / 5 / 8")
        self.max_length = max_length
        self.min_length = min_length
        self.split = split
        self.split_manifest = split_manifest
        self.test_sealed = False
        self.frozen_family_by_row = None
        self.ss3_source = str(ss3_source).strip().lower()
        if self.ss3_source == "auto":
            self.ss3_source = "q8_mapped"
        if self.ss3_source not in {"q8_mapped", "q3_direct"}:
            raise ValueError(
                f"未知 ss3_source={ss3_source}，支持: ['q8_mapped', 'q3_direct']"
            )
        self.ss3_mapping_name = str(ss3_mapping).strip().lower()
        self._ss8_to_ss3 = get_ss8_to_ss3_mapping(self.ss3_mapping_name)
        self._ss8_to_ss3_lut = np.array(
            [self._ss8_to_ss3[i] for i in range(8)], dtype=np.int64
        )
        self.ss5_mapping_name = str(ss5_mapping).strip().lower()
        self._ss8_to_ss5 = get_ss8_to_ss5_mapping(self.ss5_mapping_name)
        self._ss8_to_ss5_lut = np.array(
            [self._ss8_to_ss5[i] for i in range(8)], dtype=np.int64
        )
        self._label_transform = None
        self._ss_source_desc = "unknown"
        self.use_persistent_hdf5 = bool(use_persistent_hdf5)
        self.load_structures = bool(load_structures)
        self.structure_source = str(structure_source)
        self.turn_sidecar = open_target_sidecar(turn_sidecar_path, "turn", classic_subtype_names, allow_missing_sidecar_ids)
        self.dssp8_sidecar = open_target_sidecar(dssp8_sidecar_path, "dssp8", allow_missing=allow_missing_sidecar_ids)

        # 验证文件
        self.seq_path = self.data_dir / "sequences.h5"
        self.const_path = self.data_dir / "constraints.h5"
        self.meta_path = self.data_dir / "metadata.h5"
        self.struct_path = self.data_dir / "structures.h5"

        if not self.seq_path.exists():
            raise FileNotFoundError(f"序列文件不存在: {self.seq_path}")
        if not self.const_path.exists():
            raise FileNotFoundError(f"约束文件不存在: {self.const_path}")
        if self.load_structures and not self.struct_path.exists():
            raise FileNotFoundError(f"结构文件不存在: {self.struct_path}")

        self._seq_h5 = None
        self._const_h5 = None
        self._meta_h5 = None
        self._struct_h5 = None

        # 获取数据集大小和有效索引
        self._build_index(val_ratio, test_ratio, seed)

    def _build_index(self, val_ratio: float, test_ratio: float, seed: int):
        """构建索引: 过滤短序列, 分割数据集"""
        # 获取总大小
        with h5py.File(self.seq_path, "r") as f:
            if "sequences_padded" in f:
                total_size = f["sequences_padded"].shape[0]
            elif "sequences_varlen" in f:
                total_size = f["sequences_varlen"].shape[0]
            else:
                raise KeyError("序列数据集不存在")

        # 获取 SS 标签可用性
        with h5py.File(self.const_path, "r") as f:
            has_q8 = "ss_labels_8_padded" in f
            has_q5 = "ss_labels_5_padded" in f
            has_q3 = "ss_labels_3_padded" in f
            if self.num_classes == 5:
                if has_q8:
                    self._ss_key = "ss_labels_8_padded"
                    self._label_transform = self._map_q8_to_q5
                    self._ss_source_desc = f"q8_mapped({self.ss5_mapping_name})"
                elif has_q5:
                    self._ss_key = "ss_labels_5_padded"
                    self._ss_source_desc = "q5_direct"
                else:
                    raise KeyError("SS标签不存在: 5类任务需要 ss_labels_8_padded 或 ss_labels_5_padded")
            elif self.num_classes == 3:
                if self.ss3_source == "q8_mapped":
                    if has_q8:
                        self._ss_key = "ss_labels_8_padded"
                        self._label_transform = self._map_q8_to_q3
                        self._ss_source_desc = f"q8_mapped({self.ss3_mapping_name})"
                    elif has_q3:
                        print(
                            "警告: num_classes=3 且 ss3_source=q8_mapped，但缺少 ss_labels_8_padded；"
                            "回退为直接使用 ss_labels_3_padded"
                        )
                        self._ss_key = "ss_labels_3_padded"
                        self._ss_source_desc = "q3_direct_fallback"
                    else:
                        raise KeyError("SS标签不存在: 需要 ss_labels_8_padded 或 ss_labels_3_padded")
                else:  # q3_direct
                    if has_q3:
                        self._ss_key = "ss_labels_3_padded"
                        self._ss_source_desc = "q3_direct"
                    elif has_q8:
                        print(
                            "警告: num_classes=3 且 ss3_source=q3_direct，但缺少 ss_labels_3_padded；"
                            "回退为从 ss_labels_8_padded 在线映射"
                        )
                        self._ss_key = "ss_labels_8_padded"
                        self._label_transform = self._map_q8_to_q3
                        self._ss_source_desc = f"q8_mapped({self.ss3_mapping_name})_fallback"
                    else:
                        raise KeyError("SS标签不存在: 需要 ss_labels_3_padded 或 ss_labels_8_padded")
            else:  # num_classes == 8
                if has_q8:
                    self._ss_key = "ss_labels_8_padded"
                    self._ss_source_desc = "q8_direct"
                elif has_q5:
                    print("警告: 未找到 ss_labels_8_padded, 使用 ss_labels_5_padded 并映射到 8 类")
                    self._ss_key = "ss_labels_5_padded"
                    self._label_transform = self._map_q5_to_q8
                    self._ss_source_desc = "q5_mapped_to_q8"
                elif has_q3:
                    print("警告: 未找到 ss_labels_8_padded, 使用 ss_labels_3_padded 并映射到 8 类")
                    self._ss_key = "ss_labels_3_padded"
                    self._label_transform = self._map_q3_to_q8
                    self._ss_source_desc = "q3_mapped_to_q8"
                else:
                    raise KeyError("SS标签不存在: 需要 ss_labels_8_padded 或 ss_labels_3_padded")
            print(f"SS 标签来源: {self._ss_source_desc}, key={self._ss_key}")

        # 长度缓存: 避免每次都读取所有序列
        if self.num_classes == 3:
            cache_tag = f"{self.num_classes}_{self.ss3_source}_{self.ss3_mapping_name}"
        elif self.num_classes == 5:
            cache_tag = f"{self.num_classes}_{self.ss5_mapping_name}"
        else:
            cache_tag = f"{self.num_classes}"
        cache_path = self.data_dir / f".ss_length_cache_v2_{total_size}_{cache_tag}.json"
        if self._ss_key == "ss_labels_8_padded":
            coil_label = 7
        elif self._ss_key == "ss_labels_5_padded":
            coil_label = 4
        else:
            coil_label = 2
        if cache_path.exists():
            with open(cache_path, "r") as f:
                cache = json.load(f)
            lengths = cache["lengths"]
            valid_ss = cache["valid_ss"]
            all_coil_flags = cache.get("all_coil_flags", [False] * len(lengths))
        else:
            print(f"构建序列长度缓存 ({total_size} 条)...")
            lengths = []
            valid_ss = []
            all_coil_flags = []
            with h5py.File(self.seq_path, "r") as sf, h5py.File(self.const_path, "r") as cf:
                ss_dataset = cf[self._ss_key]
                for idx in range(total_size):
                    # 获取序列长度
                    seq_len = self._get_seq_length(sf, idx)
                    lengths.append(seq_len)

                    # 检查 SS 标签是否有效
                    ss = ss_dataset[idx]
                    L = min(seq_len, ss.shape[0]) if seq_len > 0 else ss.shape[0]
                    has_valid = (L > 0)
                    valid_ss.append(has_valid)
                    if has_valid:
                        labels = np.asarray(ss[:L], dtype=np.int64)
                        all_coil_flags.append(bool(np.all(labels == coil_label)))
                    else:
                        all_coil_flags.append(False)

            try:
                with open(cache_path, "w") as f:
                    json.dump(
                        {
                            "lengths": lengths,
                            "valid_ss": valid_ss,
                            "all_coil_flags": all_coil_flags,
                        },
                        f,
                    )
            except Exception:
                pass  # 缓存写入失败不影响运行

        # 过滤: 长度范围 + SS标签有效
        valid_flags = [
            bool(self.min_length <= lengths[i] <= self.max_length and valid_ss[i])
            for i in range(total_size)
        ]
        num_valid = int(sum(valid_flags))

        print(f"有效样本: {num_valid} / {total_size} "
              f"(长度 {self.min_length}-{self.max_length})")

        # 分割: 先在全体样本上划分, 再按长度/标签过滤。
        # 这样某条样本落在哪个 split 只取决于 (seed, total_size, ratios)，
        # 与 min_length/max_length 无关；改长度阈值不会重排 split 成员，
        # 因此不同长度设定下的 internal val/test 指标仍然同源可比。
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"未知的 split: {self.split}")

        if self.split_manifest is not None:
            manifest = _read_frozen_split(self.split_manifest, self.data_dir, total_size)
            groups = manifest["splits"]
            selected = groups[self.split]
            families = manifest.get("cath_superfamily_by_row")
            if families is not None:
                expected = {str(i) for indices in groups.values() for i in indices}
                if set(families) != expected or any(not isinstance(v, str) or not v.strip() for v in families.values()):
                    raise ValueError("incomplete CATH superfamily binding in split manifest")
                self.frozen_family_by_row = {i: families[str(i)] for i in selected}
            n_train, n_val, n_test = (len(groups[k]) for k in ("train", "val", "test"))
            self.test_sealed = manifest["test_sealed"]
            self.split_policy = "manifest_then_filter_v1"
        else:
            population = np.arange(total_size)
            rng = np.random.RandomState(seed)
            rng.shuffle(population)

            n_test = int(total_size * test_ratio)
            n_val = int(total_size * val_ratio)
            n_train = total_size - n_val - n_test

            if self.split == "train":
                selected = population[:n_train]
            elif self.split == "val":
                selected = population[n_train:n_train + n_val]
            else:
                selected = population[n_train + n_val:]
            self.split_policy = "split_then_filter_v2"

        self.indices = sorted(int(i) for i in selected if valid_flags[i])
        self._split_sizes = {
            "total_size": int(total_size),
            "num_valid": num_valid,
            "n_train": int(n_train),
            "n_val": int(n_val),
            "n_test": int(n_test),
        }
        self._split_seed = int(seed) if self.split_manifest is None else None
        self._split_ratios = {"val_ratio": float(val_ratio), "test_ratio": float(test_ratio)} if self.split_manifest is None else {}

        print(f"[{self.split}] 样本数: {len(self.indices)}")

        # 保存长度信息
        self._lengths = lengths
        self._all_coil_flags = [bool(all_coil_flags[i]) for i in self.indices]
        self.all_coil_count = int(sum(self._all_coil_flags))
        self.all_coil_ratio = float(self.all_coil_count / max(1, len(self.indices)))
        print(
            f"[{self.split}] 全C样本: {self.all_coil_count}/{len(self.indices)} "
            f"({self.all_coil_ratio:.4f})"
        )

    def split_fingerprint(self) -> Dict[str, object]:
        """
        Identify this split so results from different runs can be compared safely.

        ``policy`` distinguishes the current ``split_then_filter_v2`` scheme from the
        older filter-then-split behaviour, under which changing ``max_length``
        silently reshuffled split membership. ``index_hash`` covers the exact
        selected sample indices.
        """
        digest = hashlib.sha256(
            ",".join(str(i) for i in self.indices).encode("utf-8")
        ).hexdigest()[:16]
        return {
            "policy": getattr(self, "split_policy", "unknown"),
            "split": self.split,
            "seed": getattr(self, "_split_seed", None),
            "ratios": dict(getattr(self, "_split_ratios", {})),
            "min_length": int(self.min_length),
            "max_length": int(self.max_length),
            "num_classes": int(self.num_classes),
            "sizes": dict(getattr(self, "_split_sizes", {})),
            "num_selected": int(len(self.indices)),
            "index_hash": digest,
            **({"manifest_sha256": self.split_manifest["sha256"], "test_sealed": self.test_sealed} if self.split_manifest is not None else {}),
        }

    @staticmethod
    def _get_seq_length(seq_file: h5py.File, idx: int) -> int:
        """从 HDF5 获取序列长度"""
        if "sequences_padded" in seq_file:
            seq_bytes = seq_file["sequences_padded"][idx]
            seq_str = b"".join(seq_bytes).decode("utf-8").rstrip("\x00")
            return len(seq_str)
        elif "sequences_varlen" in seq_file:
            seq_bytes = seq_file["sequences_varlen"][idx]
            if isinstance(seq_bytes, bytes):
                return len(seq_bytes.decode("utf-8"))
            return len(seq_bytes)
        return 0

    def __len__(self) -> int:
        return len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        # h5py handle 不可跨进程序列化，worker 中会按需重开
        state["_seq_h5"] = None
        state["_const_h5"] = None
        state["_meta_h5"] = None
        state["_struct_h5"] = None
        return state

    def _ensure_h5_open(self):
        if self._seq_h5 is None:
            self._seq_h5 = h5py.File(self.seq_path, "r")
        if self._const_h5 is None:
            self._const_h5 = h5py.File(self.const_path, "r")
        if self._meta_h5 is None and self.meta_path.exists():
            self._meta_h5 = h5py.File(self.meta_path, "r")
        if self.load_structures and self._struct_h5 is None:
            self._struct_h5 = h5py.File(self.struct_path, "r")

    def close(self):
        for fp_name in ("_seq_h5", "_const_h5", "_meta_h5", "_struct_h5"):
            fp = getattr(self, fp_name, None)
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
                setattr(self, fp_name, None)

    def __del__(self):
        self.close()

    def __getitem__(self, idx: int) -> Dict:
        """
        获取单个样本

        Returns:
            {
                'sequence': str,
                'ss_labels': np.ndarray [L],  (int64, 类别索引)
                'length': int,
            }
        """
        real_idx = self.indices[idx]

        if self.use_persistent_hdf5:
            self._ensure_h5_open()
            sequence = self._read_sequence(self._seq_h5, real_idx)
            ss_labels = self._read_ss_labels(self._const_h5, real_idx, len(sequence))
            metadata = self._read_metadata(self._meta_h5, real_idx)
            structure_coords = (
                self._read_structure(self._struct_h5, real_idx, len(sequence))
                if self.load_structures
                else None
            )
        else:
            with h5py.File(self.seq_path, "r") as f:
                sequence = self._read_sequence(f, real_idx)
            with h5py.File(self.const_path, "r") as f:
                ss_labels = self._read_ss_labels(f, real_idx, len(sequence))
            structure_coords = None
            if self.load_structures:
                with h5py.File(self.struct_path, "r") as f:
                    structure_coords = self._read_structure(f, real_idx, len(sequence))
            metadata = None
            if self.meta_path.exists():
                with h5py.File(self.meta_path, "r") as f:
                    metadata = self._read_metadata(f, real_idx)

        # Keep the untruncated string for exact-hash sidecar joins; slice targets only after joining.
        sidecar_sequence = sequence
        L = min(len(sequence), self.max_length)
        sequence = sequence[:L]
        ss_labels = ss_labels[:L]
        metadata = metadata or {}
        protein_id = str(metadata.get("protein_id", f"idx_{real_idx}"))
        family_key = (self.frozen_family_by_row[real_idx] if self.frozen_family_by_row is not None
                      else str(metadata.get("family_key", self._infer_family_key(metadata, protein_id))))
        source = str(metadata.get("source", "unknown"))

        sample = {
            "sequence": sequence,
            "ss_labels": ss_labels.astype(np.int64),
            "length": L,
            "protein_id": protein_id,
            "family_key": family_key,
            "source": source,
            "dataset_index": int(real_idx),
            "is_all_coil": bool(self._all_coil_flags[idx]) if idx < len(self._all_coil_flags) else False,
        }
        if structure_coords is not None:
            sample["structure_coords"] = np.asarray(structure_coords[:L], dtype=np.float32)
        if self.turn_sidecar is not None:
            turn_targets = self.turn_sidecar.materialize(protein_id, sidecar_sequence)
            window_width = max(0, L - 3)
            sample.update({key: value[:window_width] for key, value in turn_targets.items()})
        if self.dssp8_sidecar is not None:
            sample.update(self.dssp8_sidecar.materialize(protein_id, sidecar_sequence))
            sample["dssp8_labels"] = sample["dssp8_labels"][:L]
        return sample

    @staticmethod
    def _read_sequence(f: h5py.File, idx: int) -> str:
        if "sequences_padded" in f:
            seq_bytes = f["sequences_padded"][idx]
            return b"".join(seq_bytes).decode("utf-8").rstrip("\x00")
        elif "sequences_varlen" in f:
            seq_bytes = f["sequences_varlen"][idx]
            if isinstance(seq_bytes, bytes):
                return seq_bytes.decode("utf-8")
            return str(seq_bytes)
        raise KeyError("序列数据集不存在")

    def _read_ss_labels(self, f: h5py.File, idx: int, seq_len: int) -> np.ndarray:
        """读取 SS 标签并进行必要的转换"""
        ss_data = f[self._ss_key][idx]
        L = min(seq_len, len(ss_data))
        ss_labels = np.asarray(ss_data[:L], dtype=np.int64)
        if self._label_transform is not None:
            return self._label_transform(ss_labels)
        return ss_labels

    def _read_structure(self, f: h5py.File, idx: int, seq_len: int) -> np.ndarray:
        if self.structure_source not in f:
            raise KeyError(f"结构数据集不存在: {self.structure_source}")
        coords = np.asarray(f[self.structure_source][idx], dtype=np.float32)
        L = min(seq_len, len(coords), self.max_length)
        return coords[:L]

    @staticmethod
    def _infer_family_key(meta: Dict, protein_id: str) -> str:
        for key in (
            "protein_family",
            "family",
            "cath_family",
            "cath_superfamily",
            "homologous_superfamily",
            "superfamily",
            "fold",
        ):
            if key in meta and meta[key]:
                return str(meta[key])
        pid = (protein_id or "").strip()
        if not pid:
            return "unknown"
        token = pid.split("|")[-1].split(":")[0]
        token = token.split("_")[0]
        # CATH/PDB 风格 ID 退化为前四位作为家族 proxy
        if len(token) >= 4 and token[:4].isalnum():
            return token[:4].upper()
        return token[:12]

    def _read_metadata(self, f: Optional[h5py.File], idx: int) -> Dict:
        if f is None or "metadata" not in f:
            return {}
        try:
            raw = f["metadata"][idx]
        except Exception:
            return {}
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        elif hasattr(raw, "decode"):
            try:
                raw = raw.decode("utf-8", errors="replace")
            except Exception:
                raw = str(raw)
        if isinstance(raw, str):
            try:
                meta = json.loads(raw)
            except Exception:
                meta = {"raw": raw}
        else:
            meta = {}
        protein_id = str(meta.get("protein_id") or meta.get("id") or f"idx_{idx}")
        if "protein_id" not in meta:
            meta["protein_id"] = protein_id
        meta["family_key"] = self._infer_family_key(meta, protein_id)
        return meta

    def get_sampling_weights(self, all_coil_downweight: float = 1.0) -> np.ndarray:
        weights = np.ones(len(self.indices), dtype=np.float64)
        factor = float(all_coil_downweight)
        if factor <= 0:
            factor = 1e-6
        if factor != 1.0 and len(self._all_coil_flags) == len(weights):
            flags = np.asarray(self._all_coil_flags, dtype=bool)
            weights[flags] = factor
        return weights

    def compute_class_counts(self, num_classes: int) -> np.ndarray:
        counts = np.zeros(num_classes, dtype=np.int64)
        if len(self.indices) == 0:
            return counts
        with h5py.File(self.const_path, "r") as f:
            ss_ds = f[self._ss_key]
            for real_idx in self.indices:
                seq_len = min(int(self._lengths[real_idx]), int(self.max_length))
                ss = np.asarray(ss_ds[real_idx][:seq_len], dtype=np.int64)
                if self._label_transform is not None:
                    ss = self._label_transform(ss)
                ss = ss[(ss >= 0) & (ss < num_classes)]
                if ss.size == 0:
                    continue
                binc = np.bincount(ss, minlength=num_classes)
                counts += binc[:num_classes]
        return counts

    def _map_q8_to_q3(self, ss_labels: np.ndarray) -> np.ndarray:
        arr = np.asarray(ss_labels, dtype=np.int64)
        labeled = arr >= 0
        if np.any(arr[labeled] > 7):
            raise ValueError("检测到超出 [0,7] 的 Q8 标签，无法映射到 Q3")
        mapped = np.full(arr.shape, -1, dtype=np.int64)
        mapped[labeled] = self._ss8_to_ss3_lut[arr[labeled]]
        return mapped

    def _map_q8_to_q5(self, ss_labels: np.ndarray) -> np.ndarray:
        arr = np.asarray(ss_labels, dtype=np.int64)
        labeled = arr >= 0
        if np.any(arr[labeled] > 7):
            raise ValueError("检测到超出 [0,7] 的 Q8 标签，无法映射到 Q5")
        mapped = np.full(arr.shape, -1, dtype=np.int64)
        mapped[labeled] = self._ss8_to_ss5_lut[arr[labeled]]
        return mapped

    @staticmethod
    def _map_q3_to_q8(ss_labels: np.ndarray) -> np.ndarray:
        arr = np.asarray(ss_labels, dtype=np.int64)
        # 3→8: H→H(0), E→E(1), C→C(7)
        lut = np.array([0, 1, 7], dtype=np.int64)
        valid = (arr >= 0) & (arr <= 2)
        if not np.all(valid):
            raise ValueError("检测到超出 [0,2] 的 Q3 标签，无法映射到 Q8")
        return lut[arr]

    @staticmethod
    def _map_q5_to_q8(ss_labels: np.ndarray) -> np.ndarray:
        arr = np.asarray(ss_labels, dtype=np.int64)
        # 5→8: H→H(0), E→E(1), G→G(4), T→T(2), C→C(7)
        lut = np.array([0, 1, 4, 2, 7], dtype=np.int64)
        valid = (arr >= 0) & (arr <= 4)
        if not np.all(valid):
            raise ValueError("检测到超出 [0,4] 的 Q5 标签，无法映射到 Q8")
        return lut[arr]


def ss_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    批次整理函数

    将不定长序列填充到同一长度

    Args:
        batch: SSDataset.__getitem__ 返回的列表

    Returns:
        {
            'sequences': List[str],
            'ss_labels': Tensor [B, max_len],   (int64)
            'lengths': Tensor [B],               (int64)
            'mask': Tensor [B, max_len],         (bool, True=有效位置)
        }
    """
    sequences = [item["sequence"] for item in batch]
    lengths = [item["length"] for item in batch]
    protein_ids = [item.get("protein_id", "unknown") for item in batch]
    family_keys = [item.get("family_key", "unknown") for item in batch]
    sources = [item.get("source", "unknown") for item in batch]
    dataset_indices = [int(item.get("dataset_index", -1)) for item in batch]
    is_all_coil = [bool(item.get("is_all_coil", False)) for item in batch]
    max_len = max(lengths)

    # 填充 SS 标签 (用 -1 表示 padding, 对应 ignore_index)
    padded_labels = []
    for item in batch:
        labels = item["ss_labels"]
        L = len(labels)
        if L < max_len:
            padded = np.full(max_len, -1, dtype=np.int64)
            padded[:L] = labels
        else:
            padded = labels[:max_len]
        padded_labels.append(padded)

    ss_labels = torch.tensor(np.stack(padded_labels), dtype=torch.long)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)

    # 掩码
    mask = torch.arange(max_len).unsqueeze(0) < lengths_tensor.unsqueeze(1)

    batch_dict = {
        "sequences": sequences,
        "ss_labels": ss_labels,
        "lengths": lengths_tensor,
        "mask": mask,
        "protein_ids": protein_ids,
        "family_keys": family_keys,
        "sources": sources,
        "dataset_indices": dataset_indices,
        "is_all_coil": torch.tensor(is_all_coil, dtype=torch.bool),
    }
    if "turn_presence_labels" in batch[0]:
        batch_dict.update(collate_turn_targets(batch))
    if "dssp8_labels" in batch[0]:
        batch_dict.update(collate_dssp8_targets(batch))
    if "structure_coords" in batch[0]:
        padded_coords = []
        for item in batch:
            coords = np.asarray(item["structure_coords"], dtype=np.float32)
            L = coords.shape[0]
            padded = np.full((max_len, 3), np.nan, dtype=np.float32)
            if L > 0:
                padded[:L] = coords[:max_len]
            padded_coords.append(padded)
        structure_coords = torch.tensor(np.stack(padded_coords), dtype=torch.float32)
        batch_dict["structure_coords"] = structure_coords
        batch_dict["structure_valid_mask"] = torch.isfinite(structure_coords).all(dim=-1)
    return batch_dict


def create_dataloaders(
    data_dir: str,
    num_classes: int = 8,
    max_length: int = 512,
    min_length: int = 30,
    batch_size: int = 8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.05,
    num_workers: int = 0,
    seed: int = 42,
    external_val_dir: Optional[str] = None,
    external_test_dir: Optional[str] = None,
    ss5_mapping: str = "hegtc",
    ss3_source: str = "q8_mapped",
    ss3_mapping: str = "canonical",
    all_coil_downweight: float = 1.0,
    use_persistent_hdf5: bool = True,
    load_structures: bool = False,
    structure_source: str = "structures_padded",
    contact_pair_batch_budget: Optional[int] = None,
    contact_pair_max_batch_size: Optional[int] = None,
    turn_sidecar_path: Optional[str] = None,
    dssp8_sidecar_path: Optional[str] = None,
    classic_subtype_names: Optional[List[str]] = None,
    allow_missing_sidecar_ids: bool = False,
    split_manifest: Optional[dict] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[DataLoader]]:
    """
    创建训练/验证/测试 DataLoader

    Args:
        external_val_dir: 外部验证集目录 (如 CAMEO ligand 数据集)。
                         如果提供，将使用此目录作为验证集，而不是从训练数据中划分。
        external_test_dir: 外部测试集目录。
                          如果提供，将创建额外的外部测试 DataLoader。

    Returns:
        (train_loader, val_loader, test_loader, external_test_loader)
        如果未提供 external_test_dir，external_test_loader 为 None
    """
    if split_manifest is not None and (external_val_dir or external_test_dir):
        raise ValueError("external datasets conflict with a frozen split manifest")
    train_ds = SSDataset(
        data_dir, num_classes, max_length, min_length,
        split="train", val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
        split_manifest=split_manifest,
        ss5_mapping=ss5_mapping,
        ss3_source=ss3_source, ss3_mapping=ss3_mapping,
        use_persistent_hdf5=use_persistent_hdf5,
        load_structures=load_structures,
        structure_source=structure_source,
        turn_sidecar_path=turn_sidecar_path,
        dssp8_sidecar_path=dssp8_sidecar_path,
        classic_subtype_names=classic_subtype_names,
        allow_missing_sidecar_ids=allow_missing_sidecar_ids,
    )
    if len(train_ds) == 0:
        hint = ""
        if test_ratio >= 0.99 and val_ratio <= 0.01:
            hint = (
                "\n当前为评估配置（test_ratio=1.0，全部数据为测试集），不能用于训练。"
                " 训练请用: --config ss_prediction/configs/esm2_3b.yaml ；"
                " 评估请用: python ss_prediction/evaluate.py --config ss_prediction/configs/cameo_test_esm2_3b.yaml"
            )
        raise ValueError(
            f"训练集样本数为 0。数据目录: {data_dir}\n"
            "请检查: (1) 该目录是否存在且包含 sequences.h5、constraints.h5；"
            "(2) 是否在项目根目录下运行（或 data_dir 使用绝对路径）；"
            "(3) 是否有样本满足 min_length~max_length 且 SS 标签有效。"
            f"{hint}"
        )

    # 使用外部验证集或从训练数据中划分
    if external_val_dir:
        print(f"使用外部验证集: {external_val_dir}")
        val_ds = SSDataset(
            external_val_dir, num_classes, max_length, min_length,
            split="train", val_ratio=0.0, test_ratio=0.0, seed=seed,  # 使用全部数据
            ss5_mapping=ss5_mapping,
            ss3_source=ss3_source, ss3_mapping=ss3_mapping,
            use_persistent_hdf5=use_persistent_hdf5,
            load_structures=load_structures,
            structure_source=structure_source,
            turn_sidecar_path=turn_sidecar_path,
            dssp8_sidecar_path=dssp8_sidecar_path,
        )
        print(f"外部验证集样本数: {len(val_ds)}")
    else:
        val_ds = SSDataset(
            data_dir, num_classes, max_length, min_length,
            split="val", val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
            split_manifest=split_manifest,
            ss5_mapping=ss5_mapping,
            ss3_source=ss3_source, ss3_mapping=ss3_mapping,
            use_persistent_hdf5=use_persistent_hdf5,
            load_structures=load_structures,
            structure_source=structure_source,
            turn_sidecar_path=turn_sidecar_path,
            dssp8_sidecar_path=dssp8_sidecar_path,
            classic_subtype_names=classic_subtype_names,
            allow_missing_sidecar_ids=allow_missing_sidecar_ids,
        )

    test_ds = SSDataset(
        data_dir, num_classes, max_length, min_length,
        split="test", val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
        split_manifest=split_manifest,
        ss5_mapping=ss5_mapping,
        ss3_source=ss3_source, ss3_mapping=ss3_mapping,
        use_persistent_hdf5=use_persistent_hdf5,
        load_structures=load_structures,
        structure_source=structure_source,
        turn_sidecar_path=turn_sidecar_path,
        dssp8_sidecar_path=dssp8_sidecar_path,
        classic_subtype_names=classic_subtype_names,
        allow_missing_sidecar_ids=allow_missing_sidecar_ids,
    )

    def _seed_worker(worker_id: int):
        worker_seed = (int(seed) + int(worker_id)) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(seed))

    train_sampler = None
    shuffle_train = True
    if float(all_coil_downweight) != 1.0 and train_ds.all_coil_count > 0:
        sampling_weights = train_ds.get_sampling_weights(float(all_coil_downweight))
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sampling_weights, dtype=torch.double),
            num_samples=len(sampling_weights),
            replacement=True,
            generator=loader_generator,
        )
        shuffle_train = False
        print(
            "训练采样器: 启用 allC 降权 "
            f"(factor={float(all_coil_downweight):.3f}, "
            f"allC_ratio={train_ds.all_coil_ratio:.4f})"
        )
    elif float(all_coil_downweight) != 1.0:
        print("训练采样器: allC 降权跳过（训练集没有全C样本）")

    pair_budget = int(contact_pair_batch_budget or 0)
    pair_max_batch = int(contact_pair_max_batch_size or batch_size)
    if pair_budget > 0:
        if train_sampler is not None:
            raise ValueError("contact_pair_batch_budget cannot be combined with a weighted sampler")
        selected_lengths = [
            min(int(train_ds._lengths[real_index]), int(max_length))
            for real_index in train_ds.indices
        ]
        train_batch_sampler = PairBudgetBatchSampler(
            selected_lengths, pair_budget=pair_budget,
            max_batch_size=pair_max_batch, seed=seed,
        )
        print(
            "训练采样器: contact pair-budget "
            f"(budget={pair_budget}, max_batch={pair_max_batch}, batches={len(train_batch_sampler)})"
        )
        train_loader = DataLoader(
            train_ds, batch_sampler=train_batch_sampler,
            collate_fn=ss_collate_fn, num_workers=num_workers,
            pin_memory=True, worker_init_fn=_seed_worker,
            persistent_workers=bool(num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=shuffle_train, sampler=train_sampler,
            collate_fn=ss_collate_fn, num_workers=num_workers,
            pin_memory=True, drop_last=split_manifest is None,
            worker_init_fn=_seed_worker,
            generator=loader_generator,
            persistent_workers=bool(num_workers > 0),
        )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=ss_collate_fn, num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
        persistent_workers=bool(num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        collate_fn=ss_collate_fn, num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
        persistent_workers=bool(num_workers > 0),
    )

    # 创建外部测试集 DataLoader
    external_test_loader = None
    if external_test_dir:
        print(f"使用外部测试集: {external_test_dir}")
        external_test_ds = SSDataset(
            external_test_dir, num_classes, max_length, min_length,
            split="train", val_ratio=0.0, test_ratio=0.0, seed=seed,  # 使用全部数据
            ss5_mapping=ss5_mapping,
            ss3_source=ss3_source, ss3_mapping=ss3_mapping,
            use_persistent_hdf5=use_persistent_hdf5,
            load_structures=load_structures,
            structure_source=structure_source,
            turn_sidecar_path=turn_sidecar_path,
            dssp8_sidecar_path=dssp8_sidecar_path,
        )
        print(f"外部测试集样本数: {len(external_test_ds)}")
        external_test_loader = DataLoader(
            external_test_ds, batch_size=batch_size, shuffle=False,
            collate_fn=ss_collate_fn, num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=_seed_worker,
            generator=loader_generator,
            persistent_workers=bool(num_workers > 0),
        )

    return train_loader, val_loader, test_loader, external_test_loader
