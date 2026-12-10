# Runtime Standardization Guide

This guide prevents backend-contract drift during local development when multiple API processes are running.

## Problem

If multiple local backends are active (for example `:8010`, `:8020`, `:8000`), the frontend can connect to a stale port or partial contract.

## Standard Local Workflow

1. Start one backend instance on `:8010` via `python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8010`.
2. Pin verification tools with `CAREPATH_API_ROOT=http://127.0.0.1:8010`.
3. Run contract and endpoint checks before trusting live dashboard telemetry.

## Contract Selection & Verification Commands

```bash
python scripts/runtime/select_api_root.py --json
python scripts/runtime/audit_api_contract_drift.py --json
CAREPATH_API_ROOT=http://127.0.0.1:8010 python scripts/test_endpoints.py --json
```

For full verification across backend and frontend suites:

```bash
python -m pytest backend/tests -q
cd frontend && npm run test:run && npm run build
```
