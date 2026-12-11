#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查 HDF5 目录下 DSSP 二级结构标注的正确性。

检查项:
- ss_labels_8 取值在 [0,7]，与序列长度一致
- ss_labels_3 取值在 [0,2]，且与 8 类映射一致
- 全 Coil (全 7) 样本比例（DSSP 失败时会被填成全 C）
- 各类别分布与异常值统计

用法:
    python ss_prediction/check_dssp_annotations.py --data_dir ss_prediction/cath35_pdb_dssp_hdf5
    python ss_prediction/check_dssp_annotations.py --data_dir ss_prediction/cath35_pdb_dssp_hdf5 --max_samples 500
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ss_prediction.data.ss_mapping import SS8_LABELS, SS8_TO_SS3_CANONICAL, SS8_TO_SS3_GBI_TO_C


def get_seq_length(seq_file: h5py.File, idx: int) -> int:
    if "sequences_padded" in seq_file:
        seq_bytes = seq_file["sequences_padded"][idx]
        seq_str = b"".join(seq_bytes).decode("utf-8").rstrip("\x00")
        return len(seq_str)
    if "sequences_varlen" in seq_file:
        seq_bytes = seq_file["sequences_varlen"][idx]
        if isinstance(seq_bytes, bytes):
            return len(seq_bytes.decode("utf-8"))
        return len(seq_bytes)
    return 0


def run_checks(data_dir: str, max_samples: int = 0, verbose: int = 0) -> dict:
    data_dir = Path(data_dir)
    seq_path = data_dir / "sequences.h5"
    const_path = data_dir / "constraints.h5"

    if not seq_path.exists():
        return {"ok": False, "error": f"序列文件不存在: {seq_path}"}
    if not const_path.exists():
        return {"ok": False, "error": f"约束文件不存在: {const_path}"}

    with h5py.File(seq_path, "r") as sf, h5py.File(const_path, "r") as cf:
        if "ss_labels_8_padded" not in cf:
            return {"ok": False, "error": "constraints.h5 中缺少 ss_labels_8_padded"}
        if "ss_labels_3_padded" not in cf:
            return {"ok": False, "error": "constraints.h5 中缺少 ss_labels_3_padded"}

        ss8_ds = cf["ss_labels_8_padded"]
        ss3_ds = cf["ss_labels_3_padded"]
        total = ss8_ds.shape[0]
        max_len = ss8_ds.shape[1]

        if "sequences_padded" in sf:
            n_seq = sf["sequences_padded"].shape[0]
        else:
            n_seq = sf["sequences_varlen"].shape[0]
        if n_seq != total:
            return {"ok": False, "error": f"序列数 {n_seq} 与 SS 样本数 {total} 不一致"}

        n_check = total if max_samples <= 0 else min(max_samples, total)
        seq_lengths = [get_seq_length(sf, i) for i in range(n_check)]

        # 统计
        out_of_range_8 = 0
        out_of_range_3 = 0
        length_mismatch_8 = 0
        length_mismatch_3 = 0
        all_coil_count = 0
        q8_q3_inconsistent_canonical = 0
        q8_q3_inconsistent_gbi_to_c = 0
        mismatch_positions_canonical = 0
        mismatch_positions_gbi_to_c = 0
        mapping_match_breakdown = {
            "canonical_only": 0,
            "gbi_to_c_only": 0,
            "both_match": 0,
            "neither_match": 0,
        }
        class_counts_8 = np.zeros(8, dtype=np.int64)
        class_counts_3 = np.zeros(3, dtype=np.int64)
        sample_all_coil_indices = []
        sample_bad_indices = []

        for idx in range(n_check):
            L = seq_lengths[idx]
            ss8 = np.asarray(ss8_ds[idx], dtype=np.int64)
            ss3 = np.asarray(ss3_ds[idx], dtype=np.int64)
            ss8_valid = ss8[:L]
            ss3_valid = ss3[:L]

            # 取值范围
            # -1 是数据集约定的 ignore 标签，可出现在有坐标但无 DSSP
            # 注释的位置。它不是类别值，不能参与 Q8->Q3 映射一致性比较。
            bad_8 = np.any((ss8_valid < -1) | (ss8_valid > 7))
            bad_3 = np.any((ss3_valid < -1) | (ss3_valid > 2))
            if bad_8:
                out_of_range_8 += 1
                if len(sample_bad_indices) < 5:
                    sample_bad_indices.append((idx, "ss8_out_of_range", np.unique(ss8_valid)))
            if bad_3:
                out_of_range_3 += 1
                if len(sample_bad_indices) < 5:
                    sample_bad_indices.append((idx, "ss3_out_of_range", np.unique(ss3_valid)))

            # 长度：padding 部分应为 fillvalue（8 类 7，3 类 2），不强制检查长度一致，只检查有效长度内无异常
            if L > max_len:
                length_mismatch_8 += 1
                length_mismatch_3 += 1

            # 全 Coil（8 类全为 7）
            if L > 0 and np.all(ss8_valid == 7):
                all_coil_count += 1
                if len(sample_all_coil_indices) < 10:
                    sample_all_coil_indices.append(idx)

            # 8->3 一致性（同时支持两种映射）
            paired = (ss8_valid >= 0) & (ss3_valid >= 0)
            q8_paired = ss8_valid[paired]
            q3_paired = ss3_valid[paired]
            expected_3_canonical = np.array(
                [SS8_TO_SS3_CANONICAL[int(x)] for x in q8_paired], dtype=np.int64
            )
            expected_3_gbi_to_c = np.array(
                [SS8_TO_SS3_GBI_TO_C[int(x)] for x in q8_paired], dtype=np.int64
            )
            mis_canonical = q3_paired != expected_3_canonical
            mis_gbi_to_c = q3_paired != expected_3_gbi_to_c
            exact_canonical = not np.any(mis_canonical)
            exact_gbi_to_c = not np.any(mis_gbi_to_c)

            if not exact_canonical:
                q8_q3_inconsistent_canonical += 1
                mismatch_positions_canonical += int(np.sum(mis_canonical))
            if not exact_gbi_to_c:
                q8_q3_inconsistent_gbi_to_c += 1
                mismatch_positions_gbi_to_c += int(np.sum(mis_gbi_to_c))

            if exact_canonical and exact_gbi_to_c:
                mapping_match_breakdown["both_match"] += 1
            elif exact_canonical:
                mapping_match_breakdown["canonical_only"] += 1
            elif exact_gbi_to_c:
                mapping_match_breakdown["gbi_to_c_only"] += 1
            else:
                mapping_match_breakdown["neither_match"] += 1
                if len(sample_bad_indices) < 8:
                    sample_bad_indices.append((idx, "q8_q3_inconsistent_both_mappings", None))

            # 分布
            for v in ss8_valid:
                if 0 <= v <= 7:
                    class_counts_8[v] += 1
            for v in ss3_valid:
                if 0 <= v <= 2:
                    class_counts_3[v] += 1

    total_residues_8 = class_counts_8.sum()
    total_residues_3 = class_counts_3.sum()

    # 自动识别映射版本
    if mapping_match_breakdown["neither_match"] > 0:
        inferred_mapping = "mixed_or_invalid"
    elif (
        mapping_match_breakdown["canonical_only"] > 0
        and mapping_match_breakdown["gbi_to_c_only"] == 0
    ):
        inferred_mapping = "canonical(HGI->H, B->E)"
    elif (
        mapping_match_breakdown["gbi_to_c_only"] > 0
        and mapping_match_breakdown["canonical_only"] == 0
    ):
        inferred_mapping = "gbi_to_c(H/E kept, GBI->C)"
    elif (
        mapping_match_breakdown["canonical_only"] > 0
        and mapping_match_breakdown["gbi_to_c_only"] > 0
    ):
        inferred_mapping = "mixed_dataset(two_mapping_versions)"
    else:
        inferred_mapping = "undetermined(all_samples_match_both)"

    report = {
        "ok": True,
        "data_dir": str(data_dir),
        "total_samples": total,
        "checked_samples": n_check,
        "max_length": max_len,
        "out_of_range_8": out_of_range_8,
        "out_of_range_3": out_of_range_3,
        "length_mismatch": length_mismatch_8,
        "all_coil_samples": all_coil_count,
        "all_coil_ratio": round(all_coil_count / n_check, 4) if n_check else 0,
        "q8_q3_inconsistent_canonical": q8_q3_inconsistent_canonical,
        "q8_q3_inconsistent_gbi_to_c": q8_q3_inconsistent_gbi_to_c,
        "q8_q3_inconsistent": min(
            q8_q3_inconsistent_canonical, q8_q3_inconsistent_gbi_to_c
        ),
        "q8_q3_mismatch_positions_canonical": mismatch_positions_canonical,
        "q8_q3_mismatch_positions_gbi_to_c": mismatch_positions_gbi_to_c,
        "mapping_match_breakdown": mapping_match_breakdown,
        "inferred_mapping_version": inferred_mapping,
        "class_counts_8": class_counts_8.tolist(),
        "class_counts_3": class_counts_3.tolist(),
        "class_ratio_8": (class_counts_8 / total_residues_8).tolist() if total_residues_8 else [],
        "sample_all_coil_indices": sample_all_coil_indices[:5],
        "sample_bad_indices": sample_bad_indices[:5],
    }

    if verbose:
        report["seq_lengths_sample"] = seq_lengths[:20] if len(seq_lengths) >= 20 else seq_lengths

    return report


def is_expected_mapping(report: dict, expected_mapping: str) -> bool:
    expected = str(expected_mapping).strip().lower()
    if expected in {"any", "auto", ""}:
        return True

    breakdown = report.get("mapping_match_breakdown", {})
    canonical_only = int(breakdown.get("canonical_only", 0))
    gbi_only = int(breakdown.get("gbi_to_c_only", 0))
    neither = int(breakdown.get("neither_match", 0))
    inferred = report.get("inferred_mapping_version", "")

    if expected == "canonical":
        return (gbi_only == 0) and (neither == 0)
    if expected == "gbi_to_c":
        return (canonical_only == 0) and (neither == 0)
    if expected == "mixed":
        return inferred == "mixed_dataset(two_mapping_versions)"
    if expected == "undetermined":
        return inferred == "undetermined(all_samples_match_both)"
    return False


def main():
    ap = argparse.ArgumentParser(description="检查 HDF5 目录下 DSSP 标注正确性")
    ap.add_argument("--data_dir", type=str, default="ss_prediction/cath35_pdb_dssp_hdf5", help="HDF5 数据目录")
    ap.add_argument("--max_samples", type=int, default=0, help="最多检查样本数，0 表示全部")
    ap.add_argument("--verbose", type=int, default=0, help="是否输出更多信息")
    ap.add_argument(
        "--expected_mapping",
        type=str,
        default="any",
        choices=["any", "canonical", "gbi_to_c", "mixed", "undetermined"],
        help="期望的 Q8->Q3 映射版本；any 表示不限制",
    )
    ap.add_argument(
        "--strict_expected",
        action="store_true",
        help="若期望映射不满足则返回非0退出码",
    )
    ap.add_argument(
        "--output_json",
        type=str,
        default="",
        help="可选：将检查报告写入 JSON 文件",
    )
    args = ap.parse_args()

    report = run_checks(args.data_dir, max_samples=args.max_samples, verbose=args.verbose)

    if not report.get("ok", True):
        print(f"错误: {report.get('error', 'unknown')}")
        sys.exit(1)

    print("=" * 60)
    print("DSSP 标注正确性检查报告")
    print("=" * 60)
    print(f"数据目录: {report['data_dir']}")
    print(f"总样本数: {report['total_samples']}, 本次检查: {report['checked_samples']}, max_length: {report['max_length']}")
    print()
    print("异常统计:")
    print(f"  ss8 取值超出 [0,7]: {report['out_of_range_8']} 条")
    print(f"  ss3 取值超出 [0,2]: {report['out_of_range_3']} 条")
    print(f"  序列长度超过 max_length: {report['length_mismatch']} 条")
    print(f"  8类与3类映射不一致 (canonical): {report['q8_q3_inconsistent_canonical']} 条")
    print(f"  8类与3类映射不一致 (gbi_to_c):  {report['q8_q3_inconsistent_gbi_to_c']} 条")
    print(f"  全 Coil (全为 C/7) 样本: {report['all_coil_samples']} 条 ({report['all_coil_ratio']*100:.2f}%)")
    print()
    print("映射识别:")
    print(f"  推断映射版本: {report['inferred_mapping_version']}")
    print(
        "  样本匹配分解: "
        f"canonical_only={report['mapping_match_breakdown']['canonical_only']}, "
        f"gbi_to_c_only={report['mapping_match_breakdown']['gbi_to_c_only']}, "
        f"both_match={report['mapping_match_breakdown']['both_match']}, "
        f"neither_match={report['mapping_match_breakdown']['neither_match']}"
    )
    expected_ok = is_expected_mapping(report, args.expected_mapping)
    print(f"  期望映射: {args.expected_mapping} -> {'匹配' if expected_ok else '不匹配'}")
    print()
    print("8 类 DSSP 残基分布 (H,E,T,S,G,B,I,C):")
    for i, (label, cnt) in enumerate(zip(SS8_LABELS, report["class_counts_8"])):
        pct = (cnt / sum(report["class_counts_8"]) * 100) if sum(report["class_counts_8"]) else 0
        print(f"  {label}: {cnt} ({pct:.2f}%)")
    print()
    print("3 类残基分布 (H,E,C):")
    for i, label in enumerate(["H", "E", "C"]):
        cnt = report["class_counts_3"][i]
        pct = (cnt / sum(report["class_counts_3"]) * 100) if sum(report["class_counts_3"]) else 0
        print(f"  {label}: {cnt} ({pct:.2f}%)")
    if report["sample_all_coil_indices"]:
        print()
        print("全 Coil 样本索引示例 (可能为 DSSP 失败):", report["sample_all_coil_indices"])
    if report["sample_bad_indices"]:
        print()
        print("异常样本示例:", report["sample_bad_indices"])
    print()
    passed = (
        report["out_of_range_8"] == 0
        and report["out_of_range_3"] == 0
        and report["mapping_match_breakdown"]["neither_match"] == 0
    )
    if passed and report["all_coil_ratio"] < 0.5:
        if report["inferred_mapping_version"] == "mixed_dataset(two_mapping_versions)":
            print(
                "结论: DSSP 标注检查通过（无越界；检测到两种 Q8→Q3 映射并存，"
                "建议后续统一映射策略以避免评估口径不一致）。"
            )
        elif report["inferred_mapping_version"] == "undetermined(all_samples_match_both)":
            print(
                "结论: DSSP 标注检查通过（无越界；当前样本对两种映射都兼容，"
                "暂无法区分映射版本）。"
            )
        else:
            print("结论: DSSP 标注检查通过（无越界、存在可解释的 Q8→Q3 映射；全 Coil 比例可接受）。")
    elif passed:
        print("结论: 取值与映射正确，但全 Coil 样本比例较高，建议核查是否部分样本 DSSP 计算失败。")
    else:
        print("结论: 存在异常（越界或存在两种映射都无法解释的样本），请检查数据生成或运行 fix_ss_labels 修复。")
    print("=" * 60)

    report["expected_mapping"] = args.expected_mapping
    report["expected_mapping_match"] = expected_ok
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"报告已写入: {out}")

    if args.strict_expected and not expected_ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
