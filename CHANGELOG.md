# Changes in 1.1.0

Version `1.1.0` extends [`1.0.1`](https://doi.org/10.5281/zenodo.25225248) under Zenodo concept DOI [`10.5281/zenodo.25076950`](https://doi.org/10.5281/zenodo.25076950) without altering any `v1.0.1` primary metric, frozen cohort membership or distributed `v1.0.1` checkpoint file.

- Add `weights_v1.1.0_d18_part03.tar` containing the 16 scrubbed post-freeze Tier-2 ablation checkpoints (`seeds 2024` and `3407` for `contact_blocks2`, `contact_blocks6`, `contact_triangle_lite`, `contact_linear`, `constant_contact_weight_i02_contact`, `constant_contact_weight_e11_joint`, `reference_i02_contact` and `reference_e11_joint`), bringing the distributed checkpoint collection from `64` to `80` checkpoints and completing `62/62` Supplementary Table S6 configurations (`124/124` common-cohort score cells).
- Update `manifests/checkpoints.tsv` (`80` rows), `configs/refits/` (`16` added JSON configurations; `80` total configurations in `configs/index.tsv`), `tables/supplementary/` (`47` blocks across Sheets `S1–S10`, preserving `S2–S5` and `S7–S9` byte-identically) and rebuild `Additional_file_2_Supplementary_Tables.xlsx`.
- Add Supplementary Figure `S14` (`code/build/draw_figs14_contact_head_schedule_3seed.py` and `figures/values/FigS14_contact_head_schedule_3seed_values.tsv`) showing three-seed paired short- and long-range contact AP contrasts across all ten contact-head, pair-input, adapter-scope and loss-schedule ablations.
- Expand `manifests/DATA_SOURCES.md` with full official data bank names, permanent direct web links and exact case-study/cohort accession documentation.

# Changes in 1.0.1

The [1.0.0 record](https://doi.org/10.5281/zenodo.25076951) identifies the previous version. Its files were restricted after local path metadata was identified. The original GitHub weight assets were withdrawn. Use this version’s distribution hashes and paths. Historical source hashes remain useful for provenance.

- Re-export 50 model checkpoints with portable path bindings. Include 14 other frozen checkpoints, complete 64 configuration links and supply four model-only initialization dependencies. Preserve the study freeze and distinguish source and distribution hashes.
- Correct the S6 and S10 inventory descriptions and separate the two S7 indices. Rebuild all ten workbook sheets from 44 processed tables. The 3,238 S7 records keep their measured values.
- Restore paired three-seed contrasts in Figure 5A and fix label spacing in Figure 6. Add missing replay inputs and a dedicated S13 renderer. S6 A/C remain historical. S6 B/D use current paired per-protein fixed-label SS3 scores. S9 uses contiguous merged T/S events, with paired intervals over entry clusters. These changes supersede the older panels and can change whether an interval includes zero.
- Remove device identifiers from the affected processed tables and use configurable resource bindings in the relevant scripts. Retain historical logs for provenance with explicit scope.
