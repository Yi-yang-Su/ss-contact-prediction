# ss-contact-prediction

Secondary-structure and contact prediction across training routes, residue classes and contact ranges

**Release v1.0.0 — Frozen data lock (2026-12-11).** Scientific tables, the ten-sheet supplementary workbook, and the 50-checkpoint manifest are frozen for immutable `v1.0.0` release and Zenodo archiving. See `docs/PHASE_B_STATUS.json` for lock provenance.

- **GitHub repository (immutable tag `v1.0.0`)**: https://github.com/Yi-yang-Su/ss-contact-prediction
- **Zenodo archival record & DOI (version `1.0.0`)**: https://doi.org/10.5281/zenodo.25076951
- **Companion study (`ss_upper_limit`)**: bioRxiv `BIORXIV/2026/772497` (CC BY 4.0); GitHub https://github.com/Yi-yang-Su/ss-contact-upper; Zenodo https://doi.org/10.5281/zenodo.24857099

## Contents and scope

- `code/models`, `code/data`, `code/training` and `code/evaluation` preserve modelling and evaluation source.
- `code/build` contains captured figure/workbook producers; rendered figures are excluded.
- `configs/p1` contains nine D01/E11/I02 configurations with seeds 123, 2024 and 3407.
- `configs/refits` contains the 41 declared historical/control/refit configurations (including all 4 P0 3-seed mechanistic refits).
- `manifests` contains checkpoint identities, external-container hashes and ID-only cohort lists.
- `tables` and `figures/values` retain frozen `v1.0.0` processed tables and numerical figure records.

Release `v1.0.0` freezes all scientific tables, the ten-sheet workbook (`tables/supplementary/Additional_file_2_Supplementary_Tables.xlsx`) and the 50-checkpoint manifest from the unified clean re-evaluation lock (`full_4p0`).
Compilation, contracts and hashes do not prove full replay, scientific acceptance or biological validation.
Paired main supports are 369 PDB / 2,869 CAMEO; full SS rosters are 376 / 3,050.
Registered quarterly nonoverlap is not a new claim of no training exposure.

## Weight distribution: two external channels, no binaries in Git

Git stores only `manifests/checkpoints.tsv`. The 9 P1 and 41 declared refit checkpoint files (50 weights total, 2.01 GB) are distributed outside the Git worktree via two mirrored external channels:

- **GitHub Release `v1.0.0`**: https://github.com/Yi-yang-Su/ss-contact-prediction/releases/tag/v1.0.0
- **Zenodo record `25076951`**: https://doi.org/10.5281/zenodo.25076951 (`weights_50_v1.0.0.tar`)

Every row in `manifests/checkpoints.tsv` provides filename, bytes, `n_params`, SHA-256 and both `release_asset` / `zenodo_asset` markers. Verify downloads from either channel against `manifests/checkpoints.tsv`, including after extracting `weights_50_v1.0.0.tar`.

`n_params` counts serialized model-parameter tensor elements excluding running-statistic buffers.
Frozen backbone parameters absent from a checkpoint are excluded; this does not assert the current
trainability of every stored tensor. Native checkpoint selections are preserved.
Obtain omitted pretrained backbones under their upstream terms.

## Licences, reproduction and provenance

Start with `code/REPRODUCE.md`. Original code is MIT (`LICENSE`); original processed tables and manifests
are CC BY 4.0 (`tables/LICENSE` and `manifests/LICENSE`). Upstream data, pretrained backbones,
third-party methods and weights retain their own terms; see `manifests/DATA_SOURCES.md` and `docs/SCOPE.md`.

The archived `code/build/build_supplementary_tables.py` retains its historical source annotation (`Target 2026-12-05 20:00`) verbatim; the formal frozen data lock date is `2026-12-11` (`full_4p0`), as recorded in `docs/PHASE_B_STATUS.json` and `docs/SOURCE_PROVENANCE.tsv`.

## Integrity verification

Run the offline integrity verifier on a clean clone (`git clone -c core.autocrlf=false https://github.com/Yi-yang-Su/ss-contact-prediction.git`):

```bash
python3 code/evaluation/verify_public_bundle.py
```

All tracked file checksums are locked in `SHA256SUMS` (LF line endings). Do not move or overwrite tag `v1.0.0`; any subsequent post-release update uses a new immutable tag (for example, `v1.0.1`).
