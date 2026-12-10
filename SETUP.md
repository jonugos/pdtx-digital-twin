# CarePath Digital Twin Setup

Local setup, verification, and interactive cockpit execution guide for the CarePath Digital Twin research platform.

Default local endpoints:

1. Backend API: `http://localhost:8010`
2. OpenAPI docs: `http://localhost:8010/api/docs`
3. System manifest: `http://localhost:8010/api/v3/system/manifest` (with `/api/v2/system/manifest` alias)
4. Frontend cockpit: `http://localhost:3000`

## Prerequisites

1. Python 3.11 or newer.
2. Node.js 18 or newer with npm (for frontend cockpit development/tests).
3. Windows PowerShell, macOS shell, or Linux shell.

PostgreSQL, Redis, and external authentication brokers are not required for local execution.

## Backend Setup

From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -e ".[api,dev]"
# Or directly from requirements:
pip install -r backend/requirements.txt
```

Start the backend:

```bash
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8010
```

Run backend verification checks:

```bash
python -m pytest backend/tests -q
python scripts/runtime/audit_api_contract_drift.py --json
```

## Frontend Setup

In a second terminal:

```bash
cd frontend
npm ci
npm run test:run
npm run build
npm run dev
```

Open `http://localhost:3000`. The frontend includes a built-in offline snapshot preview when the backend is not running and connects automatically to `http://127.0.0.1:8010/api/v3` when live.

## Primary FastAPI `/api/v3` Endpoints

- `GET /health`
- `GET /api/v3/system/manifest`
- `GET /api/v3/evidence/registry`
- `GET /api/v3/twin/icb-profiles`
- `GET /api/v3/twin/icb-profile`
- `POST /api/v3/twin/assimilate`
- `POST /api/v3/twin/closed-loop-sync`
- `POST /api/v3/twin/patient-micro-twin`
- `POST /api/v3/simulation/run`
- `POST /api/v3/learning/evaluate`
- `POST /api/v3/control/route-patient`
- `POST /api/v3/optimize/pareto`
- `POST /api/v3/governance/ope-gate`
- `GET /api/v3/governance/ledger`
- `POST /api/v3/governance/promote`
- `POST /api/v3/governance/rollback`
- `GET /api/v3/benchmarks/publication-results`

## Scope Boundaries

This software is computational operations research software intended for reproducible benchmarking and auditability. It is not a certified medical device and does not replace prospective clinical trials.
