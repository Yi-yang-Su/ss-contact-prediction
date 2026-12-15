# Rebuild and check the frozen r17 displays

Version 1.0.1 reproduces the revised supplementary Figures S6 and S9.

## Offline display rebuild

Start in a clean checkout. Use Python 3.13.9 and the versions in [requirements-figures.txt](build/requirements-figures.txt), with Poppler pdfinfo and pdftotext available. The environment record in ../build/render_environment.json includes the font digest and tested Poppler version. Use the bundled Matplotlib DejaVu Sans fonts, Agg and a fresh user cache. Choose a new output directory outside the checkout. Do not run with optimized Python.

    python3 -B code/evaluation/verify_public_bundle.py --root .
    python3 -B code/build/rebuild.py --output ../r17-rebuild
    python3 -B code/build/verify_rebuild.py ../r17-rebuild

The entry point runs CPU-only and consumes packaged inputs. No training, inference, backbone download, credentials or access to the originating file system is needed for this display replay. The output includes the workbook, CAMEO case selection, source values, figures and outputs.json. The as_printed folder reproduces six main figures and thirteen supplement figures. PSExternalSS is an intermediate diagram used to compose PSReadout. Screen and print output can differ across library releases. The strict reference check uses PyMuPDF at 144 dpi on the tested environment. Inspect discrepancies before accepting a new build.

## Tables

    python3 -B code/build/build_supplementary_tables.py --output ../ten-sheets.xlsx
    python3 -B code/build/verify_supplementary_tables.py ../ten-sheets.xlsx

The builder fills data-free OOXML layouts from 44 source blocks in tables/supplementary. It never reads the reference workbook. Sheet and block positions, original source identifiers, block titles and hashes are in table_sources.json. Original source digests in the workbook identify upstream data. Each distributable TSV has its own digest. The independent reader checks 10 sheets, 24,831 data rows and 439,041 populated cells including labels. S7 block 2 keeps the original zero-based index separate from the one-based source line. S6 and S10 distinguish older inventories from the 46 configurations and 92 score cells at freeze.

## Figures and checks

    python3 -B code/build/draw_main_figures.py --root . --check
    python3 -B code/build/draw_main_figures.py --root . --output ../main
    python3 -B code/build/draw_main_figures.py --synthetic ../layout-test
    python3 -B code/build/derive_cases.py ../selected-cases.tsv

The input check covers eight main sources and S6 block 5. Only the render command draws the frozen figures. Synthetic outputs are watermarked layout tests. The main figure log sizes are 104, 211, 54, 69 and 144. Figure 5A retains the historical I02 minus I01 comparison at seed 42. All-33 and explicit separation use seeds 123, 2024 and 3407, subtracting the matching P1 I02 value before computing the mean and nominal 95% t interval. The S13 case selection uses the mean of three paired differences, followed by nearest-protein selection at the interpolated percentiles. The illustrated ranks use seed 123.

The architecture plot consumes recorded component descriptions and parameter counts. It does not re-execute the archived model code. Supplementary S4, S5, S10 and S12 have reduced input tables and relative-path replay records under figures/inputs. Their approved input and output hashes are pinned in build/approved_supplementary_figure_replay.json. Archived identifiers in legacy value logs are provenance labels. They are never opened as absolute files. No residue sequence is needed in the S12 replay. The three former unfilled caption rows do not belong to the final S12 legend and have been omitted.

## Fixed-checkpoint comparisons

S6 A/C retain the historical harmonic SS5 scores in PS5. B/D use the 18 seed-specific paired differences in fixed-label SS3 macro-F1 from FigureS6_BD_current_fixed_SS3_checkpoints_per_seed.tsv. Each matched protein receives equal weight. S9 uses contiguous runs of the merged DSSP T/S class. The 108 points use route-specific and shared sets. The 18 contrasts use counts pooled over the three fixed seeds before computing each route’s F1. Resample matched proteins for S6 B/D and PDB entries for S9 B/D (5,000 draws each). The source tables include alternative estimates for provenance. The PS7, PS42 and PS43 logs refer to historical plots only. PSFixedAtlas_values.tsv and PSEventAtlas_values.tsv identify the displayed rows and source hashes.

## Model resources

Training and prediction require additional resources. Follow the separate data and checkpoint instructions in the repository README and manifests/DATA_SOURCES.md. Use the distribution hashes in the versioned manifests and the initialization inputs listed for the selected run.

## Native training/evaluation after preparing external resources

JSON snapshots are valid YAML inputs. Before running, create a separate runtime configuration resolving
data/checkpoint placeholders to downloaded hash-verified local resources; preserve the committed snapshot.
The code/ss_prediction namespace exposes the original models/data/helper imports.
Pretrained frozen backbone parameters omitted by adapter checkpoints must be obtained under upstream terms.
No bitwise training replay across arbitrary GPU/software versions is asserted.

The exact isolated C2 evaluator is preserved in code/evaluation/native/ss_prediction, separately from
current training source; use code/evaluation/native on PYTHONPATH for that captured implementation.
The December-5 orchestration source and sibling helpers retain their authenticated manifest contracts.
They need the corresponding versioned runtime manifests and frozen inputs under the configured data root.
They are not claimed to be a one-command full replay without those resources.
Endpoints and saved configuration settings are retained instead of being scientifically rewritten.

