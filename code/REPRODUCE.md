# Reproduction and verification

Run from the repository root. Weights, raw HDF5/coordinates and sequences are external inputs.
Use a prepared environment with PyTorch, NumPy, h5py, PyYAML, fair-esm, peft, pytorch-crf and tqdm
for training/evaluation, and NumPy/matplotlib/openpyxl for plotting/tables.
Optional model branches retain their dependencies. No package installation/network request was executed here.

## Offline checks

    python3 code/evaluation/verify_public_bundle.py --root .
    python3 -c 'import pathlib,py_compile; [py_compile.compile(str(p),doraise=True) for p in pathlib.Path("code").rglob("*.py")]'
    python3 code/build/draw_main_figures.py --root . --check

The --root option selects the repository root; SUBMISSION_ROOT is also recognized.
The portable renderer reads frozen source tables from tables/main, retaining logical table names.
Its check mode reads all eight real input contracts and draws nothing.
Final rendering remains subject to the source's authenticated freeze-manifest gate.

## Native training/evaluation after preparing external resources

    export PYTHONPATH="$PWD/code"
    python code/training/train.py --config configs/p1/next_p1_d01_ss_seed123.json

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

## Frozen ten-sheet workbook

Additional_file_2_Supplementary_Tables.xlsx is the formal ten-sheet frozen workbook (Sheets S1-S10,
44 source-bound blocks, 5,640 matched external comparison rows), built deterministically with exact
text precision and verified by independent XML readback. tables/supplementary/table_sources.json maps
all 44 source blocks to their public relative paths and SHA-256 digests.
Use verify_public_bundle.py to verify every repository index and SHA-256 checksum offline.

## Release v1.0.0: version and weight distribution

Checkpoint binaries are excluded from Git. Obtain the same declared
checkpoint files from GitHub Release v1.0.0 or Zenodo attachments and verify bytes/SHA-256 against
manifests/checkpoints.tsv. Its n_params counts serialized model tensor elements excluding running
buffers; omitted frozen-backbone parameters are external inputs. The actual freeze is an owner decision,
not a date embedded in a captured source file or historical source filename.
Use the immutable v1.0.0 tag and verified Zenodo version DOI for submission citations.
