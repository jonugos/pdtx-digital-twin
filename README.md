# CarePath Digital Twin (`carepath_twin`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074348.svg)](https://doi.org/10.5281/zenodo.25074348)

Companion open-source Python software package, typed FastAPI runtime, interactive React cockpit, harmonized seven-source public empirical dataset archive, and benchmark reproduction suite for bi-directional multi-scale healthcare digital twins and equity-constrained stepped-care routing. Permanently archived on Zenodo (`v1.0.0` DOI: `https://doi.org/10.5281/zenodo.25074348`).

> **Authors:** João Rocha-Gomes, MD, MSc (`jngomes@med.up.pt`, ORCID `0000-0002-8306-4952`; RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal & Norwegian Computing Center), Sandeep Pirbhulal (ORCID `0000-0003-0843-8974`; Norwegian Computing Center), and Habtamu Abie (ORCID `0000-0003-0866-5050`; Norwegian Computing Center).

---

## Implemented Modules & Empirical Benchmark Scope

The repository provides two complementary experimental suites built on the shared `src/carepath_twin` core and harmonized public extracts under `backend/data/processed/`:

1. **Equity-Constrained Treatment Routing & Health-Economic Benchmark Suite (`scripts/generate_publication_assets.py`):**
   - Links seven public sources: NHS England Talking Therapies 2023 to 2024 Annual Report (`1,829,202` total referrals, `530,229` internet-enabled therapy sessions, `321` NHS organizations / `42` ICBs), 117-month NHS MHSDS activity series (`2,560,197` extract rows, April 2016 to December 2025), OHID Fingertips Profile 50 (`150,980` rows), `421` completed ClinicalTrials.gov PDTx studies (`59` participant-flow arms), NICE HTE8/HTE9, PSSRU unit costs, and Furukawa-Mukuria EQ-5D-3L utility crosswalks.
   - Evaluates seven routing policies across `20` paired Common Random Numbers (CRN) replications and four stress regimes (`560` complete 365-day clinic runs) plus all `42` NHS England ICBs, combining cross-fitted doubly robust causal debiasing, propensity-weighted Mondrian conformal risk shielding, interior Bayesian Online Changepoint Detection (`BOCPD`), Halfin-Whitt Capacity- and Equity-Constrained Routing (`CECR`), heteroscedastic Cholesky Stochastic Kriging optimization, Picard fluid queue-spillover equilibrium analysis, and anytime-valid empirical Bernstein betting e-process safety gating (`E_1282 = 1,062.82 >= 20`).

2. **Bi-Directional Multi-Scale Digital Twin & VVUQ Suite (`scripts/generate_multiscale_twin_benchmarks.py`):**
   - Implements live discrete-event queue state cloning (active clinician slots, patience clocks, and dual shadow prices) over a typed service graph, a 5D Sequential Monte Carlo (SMC) filter with Normalized Innovation Squared (NIS) checks and epistemic-aleatoric uncertainty partitioning, burn-in-free interior BOCPD adaptation with precision tempering, and a 2D conjugate Kalman patient micro-twin for early Week-2 trajectory rescue across Mental Health Stepped Care, Urgent Ambulatory Fast-Track, and Elective Surgical Referral-to-Treatment (RTT) topologies.

---

## Repository Structure

```text
src/carepath_twin/          # Core Python simulation, 5D SMC, Kalman, CECR control, Stochastic Kriging & OPE library
backend/                    # FastAPI service (/health, /api/v3/*), ETL pipelines, SQLAlchemy store & pytest suite
backend/data/processed/     # Harmonized public NHS Talking Therapies, MHSDS, WLMDS, OHID & ClinicalTrials.gov artifacts
frontend/                   # Interactive React + TypeScript cockpit & Vitest suite
scripts/                    # 20-seed benchmark generators, data connectors & runtime contract verification
docs/                       # Benchmark JSON snapshots (V3_EXPERIMENTAL_RESULTS.json, MULTISCALE_TWIN_BENCHMARKS.json) & provenance docs
```

---

## System & Hardware Requirements

- **Operating System:** Tested on Windows 11 (64-bit) and Linux (`x86_64`) with Python `>= 3.11` (Node.js `>= 18` optional for frontend development).
- **Software Dependencies:** Declared in [`pyproject.toml`](pyproject.toml) and [`backend/requirements.txt`](backend/requirements.txt) (`numpy>=1.26.0`, `scipy>=1.11.0`, `pandas>=2.2.0`, `pyarrow>=15.0.0`, `scikit-learn>=1.4.0`, `statsmodels>=0.14.0`, `simpy>=4.1.0`, `matplotlib>=3.9.0`, `seaborn>=0.13.0`, plus `fastapi`, `uvicorn`, `pydantic`, `sqlalchemy`, `pytest`).
- **Hardware:** Standard CPU workstation or laptop (`>= 8 GB` RAM). No GPU is required; 1,000-patient Kalman assimilation runs in `233 ms`, and 180-day discrete-event rollouts run in `1.9` to `2.9 s`.

---

## Installation & Verification

```bash
# Typical installation time: 2 to 3 minutes
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[api,dev]"
# Alternative requirements install:
pip install -r backend/requirements.txt
```

### Quick Software Verification (Expected runtime: < 45 seconds on CPU)

```bash
# 1. Run backend scientific & API test suite (36 tests)
python -m pytest backend/tests -q

# 2. Verify frontend <-> FastAPI OpenAPI route parity
python scripts/runtime/audit_api_contract_drift.py --json
```

**Expected Outcome:**
- `pytest backend/tests -q` passes `36/36` tests.
- `audit_api_contract_drift.py --json` reports `"missing_in_backend_count": 0`.

### Benchmark & Diagnostic Reproduction

```bash
# 7x4 CRN routing, health-economic & 42-ICB suite (outputs -> outputs/figures/clinical_routing/)
python scripts/generate_publication_assets.py --replications 20 --seed 2026

# Warm-start cloning, 5D SMC scaling, Kalman micro-twin & multi-pathway suite (outputs -> outputs/figures/multiscale_twin/)
python scripts/generate_multiscale_twin_benchmarks.py --replications 20 --seed 2026

# Architecture & pathway schematics (outputs -> outputs/figures/schematics/)
python scripts/generate_architecture_schematics.py

# Fast 7-policy x 4-regime CRN summary suite (CLI runner)
python scripts/run_ce_c3t_publication_suite.py --replications 20 --seed 2026

# Re-render diagnostic figures from archived benchmark JSON files
python scripts/generate_publication_assets.py --figures-only
python scripts/generate_multiscale_twin_benchmarks.py --figures-only --skip-graphical-abstract
```

### Interactive Backend & Frontend Cockpit (Optional)

```bash
# Terminal 1: Start FastAPI backend on port 8010
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8010

# Terminal 2: Run frontend checks & launch React cockpit on port 3000
cd frontend
npm ci
npm run test:run
npm run build
npm run dev
```

---

## Data Provenance, Funding & License

- All primary calibration files derive from publicly available aggregated statistical releases from NHS England Digital (`https://digital.nhs.uk`), OHID Fingertips (`https://fingertips.phe.org.uk`), and ClinicalTrials.gov (`https://clinicaltrials.gov`) with zero individual patient-identifiable data; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
- **Funding:** Developed in the context of the ENFIELD Lighthouse Adaptive AI challenge and supported by the European Union via the `oc3-2025-TES-01` Open Call issued and implemented by the ENFIELD (European Lighthouse to Manifest Trustworthy and Green AI) project under Grant Agreement No. `101120657`, and by the Research Council of Norway through the SFI Norwegian Centre for Cybersecurity in Critical Sectors (NORCICS) under Project No. `310105` and the International Alliance for Strengthening Cybersecurity and Privacy in Healthcare (CybAlliance) under Project No. `337316`.
- **License:** Project source code and documentation are distributed under the [MIT License](LICENSE). Third-party statutory NHS, OHID, and ClinicalTrials.gov source tables remain governed by their respective upstream licences (including the UK Open Government Licence).
