# Open Source Readiness Checklist

Public release readiness summary for CarePath Digital Twin.

## 1. Purpose and Audience Clarity

1. `README.md` states the clinical-operational problems addressed by the platform.
2. Target audiences are explicit (health operations researchers, digital health methodologists, service planners).
3. Scope boundaries and non-clinical-device disclaimers are clearly stated.

## 2. Legal and Governance

1. `LICENSE` applies MIT terms to project source code and documentation.
2. External dataset licensing boundaries are documented in `docs/DATA_PROVENANCE.md`.
3. Statistical governance promotion uses explicit anytime-valid e-process gating plus human sign-off.

## 3. Contributor & Reproducibility Readiness

1. `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, `pyproject.toml`, and `.zenodo.json` are present at repository root.
2. Backend tests (`python -m pytest backend/tests -q`), API contract audit (`python scripts/runtime/audit_api_contract_drift.py --json`), and frontend Vitest/Vite checks run cleanly without secrets or external cloud dependencies.

## 4. Scope Boundary

The repository provides reproducible research software and simulation benchmarks grounded in public aggregated statistics. It does not claim:

1. autonomous unsupervised clinical prescribing;
2. production medical-device certification;
3. live EHR efficacy without a prospective clinical trial.
