# ss-contact-prediction

Secondary-structure and contact prediction across training routes, residue classes and contact ranges

[Version 1.1.0 source](https://github.com/Yi-yang-Su/ss-contact-prediction/tree/v1.1.0) · [Release files](https://github.com/Yi-yang-Su/ss-contact-prediction/releases/tag/v1.1.0) · [Changes](CHANGELOG.md) · [Citation](CITATION.cff)

## What this version covers

The 11 December 2026 study freeze includes the original nine P1 checkpoints and 71 other fitted models. The 80 checkpoints cover all 62 of 62 configurations in supplementary Table S6 (124/124 common-cohort evaluation cells). The full PDB and CAMEO cohorts contain 376 and 3,050 proteins. The common sets contain 369 and 2,869. See [study scope](docs/SCOPE.md) for the comparisons.

The [figure index](docs/DISPLAY_INDEX.tsv) maps the current figure numbers to the display data or diagram scripts. The processed inputs reproduce the 10-sheet workbook and 20 figures (Figures 1–6 and S1–S14) without training or inference. Follow the [tested rebuild procedure](code/REPRODUCE.md) in a clean checkout. Model evaluation requires separate data and the matching ESM-2 backbone. The [data guide](manifests/DATA_SOURCES.md) explains how to retrieve source material, match the frozen cohorts and check the expected hashes. It also explains the limits of independent reconstruction.

## Files and verification

Use the versioned code ZIP or a checkout of the tag. The ZIP and the checkout have the same tracked files. From the directory containing the downloaded assets, check their integrity before extraction.

~~~sh
sha256sum -c SHA256SUMS_v1.1.0.txt
mkdir -p resources
tar -xf weights_v1.0.1_part01-of-02.tar -C resources
tar -xf weights_v1.0.1_part02-of-02.tar -C resources
tar -xf weights_v1.1.0_d18_part03.tar -C resources
tar -xf initialization_v1.0.1.tar -C resources
unzip ss-contact-prediction-v1.1.0.zip
cd ss-contact-prediction-v1.1.0
sha256sum -c SHA256SUMS
python3 -B code/evaluation/verify_public_bundle.py --root .
python3 -B code/evaluation/verify_weight_inputs.py --weights ../resources/weights --teachers ../resources/teacher_inputs
~~~

The TARs are independent archives. Each study run is in exactly one of the three weight files (two v1.0.1 base archives plus the v1.1.0 D18 completion archive). Four model-only initialization inputs are stored separately for 37 dependent runs. The [checkpoint manifest](manifests/checkpoints.tsv) gives the archive name, member path, run, seed, configuration, source and distribution digests. The [initialization manifest](manifests/teacher_dependencies.tsv) links each dependency to its distinct model-only export. A final D01 checkpoint at the same seed cannot replace it. The original hashes in Table S1 identify training outputs. Verify distributed bytes against the distribution columns.

## Example configuration check

From the source directory, the following example checks local binaries and writes a new configuration outside the repository. Use a fresh runtime filename. The inference-only flag skips the training-directory check. This command does not run the model.

~~~sh
mkdir -p ../runtime
python3 -B code/evaluation/resolve_checkpoint.py reference_i02_contact_seed123 --weights ../resources/weights --teachers ../resources/teacher_inputs --data ../resources/data --output ../runtime --write ../runtime/runtime.json --inference-only
~~~

The [environment record](docs/ENVIRONMENT.md) separates display replay from model evaluation. Legacy queue drivers and archived file names document historical procedures. They depend on their original runtime manifests. Do not use a historical driver as a general-purpose benchmark entry point.

## Terms

Original code is licensed under [MIT](LICENSE). Original processed tables, metadata and checkpoint contributions, including the four initialization exports, are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party inputs and pretrained components retain their own terms. No rights to third-party inputs are granted by the file lists. The original HDF5 files, sequences, structure archives and ESM backbone are excluded.
