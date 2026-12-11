# Release v1.0.0 Verification and Archival Reference

This repository represents the frozen `v1.0.0` release (`2026-12-11`, `full_4p0` data lock) accompanying *Secondary-structure and contact prediction across training routes, residue classes and contact ranges*.

## Canonical Release Identifiers

- **GitHub repository**: https://github.com/Yi-yang-Su/ss-contact-prediction
- **Immutable release tag**: `v1.0.0` (https://github.com/Yi-yang-Su/ss-contact-prediction/tree/v1.0.0)
- **GitHub Release assets**: https://github.com/Yi-yang-Su/ss-contact-prediction/releases/tag/v1.0.0
- **Zenodo archival DOI**: https://doi.org/10.5281/zenodo.25076951
- **Companion study (`ss_upper_limit`)**: bioRxiv `BIORXIV/2026/772497`; GitHub https://github.com/Yi-yang-Su/ss-contact-upper; Zenodo https://doi.org/10.5281/zenodo.24857099

## External Weights and Hash Verification

The Git worktree contains no checkpoint binaries. `manifests/checkpoints.tsv` indexes all 9 P1 and 41 declared refit checkpoints (50 checkpoints total, 2.01 GB) by filename, byte size, serialized `n_params`, and SHA-256 checksum, with dual-channel markers for both GitHub Release `v1.0.0` and Zenodo (`weights_50_v1.0.0.tar`).

Verify every downloaded checkpoint against `manifests/checkpoints.tsv` (or `UPLOAD_ASSETS_50_SHA256SUMS.txt` on Zenodo/GitHub Release):

```bash
sha256sum -c UPLOAD_ASSETS_50_SHA256SUMS.txt
```

## Repository Line-Ending and Offline Integrity Check

Clone with LF line endings preserved so `SHA256SUMS` remains byte-exact on Windows and Unix:

```bash
git clone -c core.autocrlf=false https://github.com/Yi-yang-Su/ss-contact-prediction.git
cd ss-contact-prediction
python3 code/evaluation/verify_public_bundle.py
```

Do not overwrite or move tag `v1.0.0`. Any post-release revision must be published under a new immutable version tag (for example, `v1.0.1`).
