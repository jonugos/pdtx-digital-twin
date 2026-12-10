# Contributing

Thanks for considering a contribution.

This project mixes clinical-pathway simulation, adaptive ML governance, and operational decision tooling. Keep contributions explicit, testable, and auditable.

## Contribution Types

1. Bug fixes (backend, frontend, simulation).
2. Tests and validation hardening.
3. Connector and dataset integration improvements.
4. Documentation and reproducibility improvements.
5. Governance and safety guardrail improvements.

## Development Setup

### Backend

```bash
cd backend
python -m venv venv
# Windows
.\venv\Scripts\Activate.ps1
# Linux/macOS
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Testing

Run backend tests:

```bash
python -m pytest backend/tests -q
python -m pytest backend/services/etl/tests -q
```

Run the end-to-end demo cycle:

```bash
python backend/scripts/demo_adaptive_cycle.py --samples 80 --reset-demo-data --json
```

Run frontend tests:

```bash
cd frontend
cmd /c npm run test:run
```

## Pull Request Guidelines

1. Keep PRs focused (one concern per PR when possible).
2. Include tests for behavior changes.
3. Document API/schema changes in the PR description.
4. State known limitations and follow-up work.
5. Avoid unrelated formatting-only churn.

## Coding Standards

1. Prefer explicit types and predictable data contracts.
2. Keep auditability in mind for adaptive/retraining logic.
3. Preserve safety checks and do not silently relax thresholds.
4. Keep docs aligned with implemented behavior.

## Commit Message Guidance

Use concise, descriptive messages, for example:

1. `feat(adaptive): add subgroup guardrail in recommendation gate`
2. `fix(etl): preserve UUID patient_id during feature upsert`
3. `docs(open-source): add security and contribution guides`

## Clinical and Safety Note

Changes that affect clinical recommendation behavior, governance gates, or retraining policy should include:

1. Risk statement.
2. Validation evidence (tests/metrics).
3. Rollback strategy.
