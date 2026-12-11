# Scope and the two manuscripts

This repository supports manuscript A, the secondary-structure and contact benchmark (*Secondary-structure and contact prediction across training routes, residue classes and contact ranges*), archived at https://doi.org/10.5281/zenodo.25076951 (`v1.0.0`).
D01, E11 and I02 routes, controlled refits, same-protocol evaluation, homology filtering and quarterly
comparisons retain separate populations, supports and model-selection definitions.
The supplied mapping/scoring code defines the operational five-state alphabet and contact-distance conventions.

Companion manuscript B (*Inference-time information and reference selection in protein structure recovery*, `ss_upper_limit`) studies inference-time information and natural-reference upper limits and is publicly released separately:
- Preprint: bioRxiv `BIORXIV/2026/772497` (2026-12-10, CC BY 4.0)
- GitHub: https://github.com/Yi-yang-Su/ss-contact-upper
- Zenodo: https://doi.org/10.5281/zenodo.24857099

Companion tables and cohorts must not replace manuscript A's frozen support or model-selection rules.

All included tables, manifests and the ten-sheet workbook reflect the formal 2026-12-11 frozen data lock
(`v1.0.0`, `full_4p0`: 9 P1 + 41 declared refits = 50 checkpoints). Original manuscript sources,
raw atom data, DSSP dumps, checkpoint binaries and training logs are excluded from Git.
Receipt hashes establish provenance, not independent biological validation.
