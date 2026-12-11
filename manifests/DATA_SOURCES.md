# Data sources

The official links below were not accessed during this offline preparation.
No original coordinates, DSSP assignments, sequences or model weights are distributed here.

| Source | Official acquisition route | Exported binding |
| --- | --- | --- |
| PDB | https://www.rcsb.org/ ; https://files.wwpdb.org/ | Target IDs and registered frozen-container hashes |
| CAMEO | https://www.cameo3d.org/ | Target IDs and full/common cohort membership |
| CATH | https://www.cathdb.info/ | CATH-filter flags and cohort IDs |
| AlphaFold DB | https://alphafold.ebi.ac.uk/ | AFDB/union filter flags |
| Weights | https://doi.org/10.5281/zenodo.25076951 (and GitHub Release v1.0.0) | SHA-256, bytes and stored-parameter counts |

Follow each source's current terms, attribution and version history when obtaining it.
data_files.tsv records hashes of frozen HDF5 containers, not of individual original PDB coordinate files.
An accession or filename alone is not a byte-identity check. All inputs are bound to the formal 2026-12-11 v1.0.0 frozen data lock (`full_4p0`).
No access to author-only workspaces is implied by this manifest.
