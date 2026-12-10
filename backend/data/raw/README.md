# Raw Public Datasets (Local Repro Cache)

This directory stores raw public files used by the v4 paper validation baseline.

Core local cache path:
- `backend/data/raw/public_validation/`

Primary command:
```bash
python scripts/bootstrap_public_validation_datasets.py
```

What this does:
1. Downloads the core raw datasets (`nhs_wlmds`, `bpi_challenge`) into project-local folders.
2. Writes checksum and size metadata to `backend/data/raw/public_validation/manifest_v4.json`.
3. Verifies the corresponding processed parquet artifacts in `backend/data/processed/`.

Notes:
1. Raw files are intentionally ignored by git because they can be large and are externally reproducible.
2. The manifest file is kept for auditability and rerun traceability.
