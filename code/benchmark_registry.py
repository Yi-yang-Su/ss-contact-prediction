"""
External benchmark registry for datasets prepared from external_benchmark workspaces.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Iterable, List


PROJECT_ROOT = Path(os.environ.get("MAX_ENT_DISTOGRAM_ROOT", Path(__file__).resolve().parent.parent))
UPPER_LIMIT_ROOT = Path(os.environ.get("EXTERNAL_BENCHMARK_ROOT", "benchmarks"))
BENCHMARK_WORKSPACE_ROOT = Path(
    os.environ.get("SS_BENCHMARK_WORKSPACE_ROOT", UPPER_LIMIT_ROOT / "benchmarks")
)
HDF5_DATASET_ROOT = Path(
    os.environ.get("SS_HDF5_DATASET_ROOT", PROJECT_ROOT / "ss_prediction" / "hdf5_dataset")
)


@dataclass(frozen=True)
class BenchmarkDataset:
    dataset_id: str
    workspace_name: str
    display_name: str
    description: str
    hdf5_dir_name: str
    group: str = "legacy"
    status: str = "active"

    @property
    def workspace_dir(self) -> Path:
        return BENCHMARK_WORKSPACE_ROOT / self.workspace_name

    @property
    def phase1_targets_tsv(self) -> Path:
        return self.workspace_dir / "outputs" / "phase1" / "nonredundant_targets.tsv"

    @property
    def phase3_dssp_dir(self) -> Path:
        return self.workspace_dir / "outputs" / "phase3" / "dssp_pdb"

    @property
    def phase3_manifest(self) -> Path:
        return self.workspace_dir / "outputs" / "phase3" / "dssp_pdb_manifest.tsv"

    @property
    def hdf5_dir(self) -> Path:
        return HDF5_DATASET_ROOT / self.hdf5_dir_name


BENCHMARK_DATASETS: List[BenchmarkDataset] = [
    # The CATH35 corpus is the source for candidate-specific seeded internal
    # holdouts. The evaluator must preserve each checkpoint config's split.
    BenchmarkDataset(
        dataset_id="internal_test",
        workspace_name="cath35_internal_holdout_run",
        display_name="CATH35 Internal Holdout (candidate-config split)",
        description="CATH35 HDF5 evaluated on the candidate config's seeded internal test partition; historical membership is separately audited",
        hdf5_dir_name="cath35_pdb_mapping_dssp_hdf5",
        group="legacy_auxiliary",
        status="active",
    ),
    # Historical auxiliary CAMEO-Ligand HDF5 used by archived experiment
    # configs. Keep this separate from the prospective CAMEO time-split NR25.
    BenchmarkDataset(
        dataset_id="cameo",
        workspace_name="cameo_ligand_run",
        display_name="CAMEO Ligand (legacy auxiliary)",
        description="Archived auxiliary CAMEO Ligand dataset; distinct from the 2025-02+ CAMEO time-split NR25 benchmark",
        hdf5_dir_name="cameo_ligand_hdf5",
        group="legacy_auxiliary",
        status="active",
    ),
    BenchmarkDataset(
        dataset_id="cb513",
        workspace_name="cb513_run",
        display_name="CB513",
        description="external_benchmark classical CB513 benchmark workspace",
        hdf5_dir_name="upper_limit_cb513_hdf5",
        group="legacy",
    ),
    BenchmarkDataset(
        dataset_id="cb513_unique",
        workspace_name="cb513_unique_run",
        display_name="CB513 Unique",
        description="external_benchmark CB513 unique benchmark workspace",
        hdf5_dir_name="upper_limit_cb513_unique_hdf5",
        group="retired",
        status="retired",
    ),
    BenchmarkDataset(
        dataset_id="ts115",
        workspace_name="ts115_run",
        display_name="TS115",
        description="external_benchmark TS115 benchmark workspace",
        hdf5_dir_name="upper_limit_ts115_hdf5",
        group="legacy",
    ),
    BenchmarkDataset(
        dataset_id="casp13",
        workspace_name="casp13_run",
        display_name="CASP13",
        description="external_benchmark CASP13 public whole-target workspace",
        hdf5_dir_name="upper_limit_casp13_hdf5",
        group="retired",
        status="retired",
    ),
    BenchmarkDataset(
        dataset_id="casp13_full",
        workspace_name="casp13_full_run",
        display_name="CASP13 Full",
        description="external_benchmark CASP13 invitees whole-target workspace",
        hdf5_dir_name="upper_limit_casp13_full_hdf5",
        group="legacy",
    ),
    BenchmarkDataset(
        dataset_id="casp14",
        workspace_name="casp14_run",
        display_name="CASP14",
        description="external_benchmark CASP14 public whole-target workspace",
        hdf5_dir_name="upper_limit_casp14_hdf5",
        group="retired",
        status="retired",
    ),
    BenchmarkDataset(
        dataset_id="casp14_full",
        workspace_name="casp14_full_run",
        display_name="CASP14 Full",
        description="external_benchmark CASP14 invitees whole-target workspace",
        hdf5_dir_name="upper_limit_casp14_full_hdf5",
        group="main",
    ),
    BenchmarkDataset(
        dataset_id="casp15",
        workspace_name="casp15_run",
        display_name="CASP15",
        description="external_benchmark CASP15 public TS-domain workspace",
        hdf5_dir_name="upper_limit_casp15_hdf5",
        group="main",
    ),
    BenchmarkDataset(
        dataset_id="casp16",
        workspace_name="casp16_run",
        display_name="CASP16",
        description="CASP16 regular monomer/domain benchmark workspace",
        hdf5_dir_name="upper_limit_casp16_hdf5",
        group="main",
        status="planned",
    ),
    BenchmarkDataset(
        dataset_id="pdb_timesplit_nr25",
        workspace_name="pdb_timesplit_nr25_run",
        display_name="PDB Time-Split NR25",
        description="Strictly time-split nonredundant PDB benchmark with <=25% identity against training data",
        hdf5_dir_name="pdb_timesplit_nr25_hdf5",
        group="main",
        status="active",
    ),
    BenchmarkDataset(
        dataset_id="pdb_timesplit_2025_02_nr25",
        workspace_name="pdb_timesplit_2025_02_nr25_run",
        display_name="PDB Time-Split 2025-02+ NR25",
        description="PDB structures released from 2025-02-01 through 2026-09-12, internally NR25, filtered against training data, and >=80% modeled",
        hdf5_dir_name="pdb_timesplit_2025_02_nr25_hdf5",
        group="prospective",
        status="active",
    ),
    BenchmarkDataset(
        dataset_id="cameo_timesplit_2025_02_nr25",
        workspace_name="cameo_timesplit_2025_02_nr25_run",
        display_name="CAMEO Time-Split 2025-02+ NR25",
        description="CAMEO protein entities dated from 2025-02-01 through 2026-09-12, internally NR25, filtered against training data, and >=80% modeled",
        hdf5_dir_name="cameo_timesplit_2025_02_nr25_hdf5",
        group="prospective",
        status="active",
    ),
    # Quarterly drift strata. Windows are mutually disjoint, but the planned
    # 2025Q2-2026Q3 windows overlap the frozen 2025-02+ observation period;
    # they are not independent post-cutoff holdouts and must not drive selection.
    BenchmarkDataset("pdb_future_2025q2_nr25", "pdb_future_2025q2_nr25_run", "PDB Future 2025 Q2 NR25", "PDB released 2025-04-01 through 2025-06-30; NR25 against training", "pdb_future_2025q2_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("pdb_future_2025q3_nr25", "pdb_future_2025q3_nr25_run", "PDB Future 2025 Q3 NR25", "PDB released 2025-07-01 through 2025-09-30; NR25 against training", "pdb_future_2025q3_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("pdb_future_2025q4_nr25", "pdb_future_2025q4_nr25_run", "PDB Future 2025 Q4 NR25", "PDB released 2025-10-01 through 2025-12-31; NR25 against training", "pdb_future_2025q4_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("pdb_future_2026q1_nr25", "pdb_future_2026q1_nr25_run", "PDB Future 2026 Q1 NR25", "PDB released 2026-01-01 through 2026-03-31; NR25 against training", "pdb_future_2026q1_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("pdb_future_2026q2_nr25", "pdb_future_2026q2_nr25_run", "PDB Future 2026 Q2 NR25", "PDB released 2026-04-01 through 2026-06-30; NR25 against training", "pdb_future_2026q2_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("cameo_future_2025q2_nr25", "cameo_future_2025q2_nr25_run", "CAMEO Future 2025 Q2 NR25", "CAMEO targets dated 2025-04-01 through 2025-06-30; NR25 against training", "cameo_future_2025q2_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("cameo_future_2025q3_nr25", "cameo_future_2025q3_nr25_run", "CAMEO Future 2025 Q3 NR25", "CAMEO targets dated 2025-07-01 through 2025-09-30; NR25 against training", "cameo_future_2025q3_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("cameo_future_2025q4_nr25", "cameo_future_2025q4_nr25_run", "CAMEO Future 2025 Q4 NR25", "CAMEO targets dated 2025-10-01 through 2025-12-31; NR25 against training", "cameo_future_2025q4_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("cameo_future_2026q1_nr25", "cameo_future_2026q1_nr25_run", "CAMEO Future 2026 Q1 NR25", "CAMEO targets dated 2026-01-01 through 2026-03-31; NR25 against training", "cameo_future_2026q1_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("cameo_future_2026q2_nr25", "cameo_future_2026q2_nr25_run", "CAMEO Future 2026 Q2 NR25", "CAMEO targets dated 2026-04-01 through 2026-06-30; NR25 against training", "cameo_future_2026q2_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("pdb_future_2026q3_nr25", "pdb_future_2026q3_nr25_run", "PDB Future 2026 Q3 NR25", "PDB released 2026-07-01 through 2026-09-30; NR25 against training", "pdb_future_2026q3_nr25_hdf5", "future", "planned"),
    BenchmarkDataset("cameo_future_2026q3_nr25", "cameo_future_2026q3_nr25_run", "CAMEO Future 2026 Q3 NR25", "CAMEO targets dated 2026-07-01 through 2026-09-30; NR25 against training", "cameo_future_2026q3_nr25_hdf5", "future", "planned"),
]

BENCHMARK_DATASET_MAP: Dict[str, BenchmarkDataset] = {
    item.dataset_id: item for item in BENCHMARK_DATASETS
}

BENCHMARK_GROUPS: Dict[str, List[str]] = {
    "main": [
        "casp14_full",
        "casp15",
        "casp16",
        "pdb_timesplit_nr25",
    ],
    "legacy": [
        "cb513",
        "ts115",
        "casp13_full",
    ],
    "retired": [
        "cb513_unique",
        "casp13",
        "casp14",
    ],
    "prospective": [
        "pdb_timesplit_2025_02_nr25",
        "cameo_timesplit_2025_02_nr25",
    ],
}

BENCHMARK_GROUP_MAP: Dict[str, List[BenchmarkDataset]] = {
    group_name: [BENCHMARK_DATASET_MAP[item] for item in dataset_ids]
    for group_name, dataset_ids in BENCHMARK_GROUPS.items()
}


def resolve_benchmark_datasets(dataset_ids: Iterable[str] | None = None) -> List[BenchmarkDataset]:
    if dataset_ids is None:
        return list(BENCHMARK_DATASETS)
    resolved: List[BenchmarkDataset] = []
    for dataset_id in dataset_ids:
        key = str(dataset_id).strip().lower()
        if key == "all":
            return list(BENCHMARK_DATASETS)
        if key in BENCHMARK_GROUP_MAP:
            resolved.extend(BENCHMARK_GROUP_MAP[key])
            continue
        if key not in BENCHMARK_DATASET_MAP:
            valid_datasets = ", ".join(BENCHMARK_DATASET_MAP)
            valid_groups = ", ".join(BENCHMARK_GROUP_MAP)
            raise KeyError(
                f"Unknown benchmark dataset '{dataset_id}'. "
                f"Valid datasets: {valid_datasets}. Valid groups: {valid_groups}"
            )
        resolved.append(BENCHMARK_DATASET_MAP[key])
    deduped: List[BenchmarkDataset] = []
    seen: set[str] = set()
    for item in resolved:
        if item.dataset_id in seen:
            continue
        seen.add(item.dataset_id)
        deduped.append(item)
    return deduped
