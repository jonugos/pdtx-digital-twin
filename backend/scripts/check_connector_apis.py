"""
Run live API connectivity probes for all configured ETL connectors.

Usage:
  python backend/scripts/check_connector_apis.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def _bootstrap_import_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    backend_root = repo_root / "backend"
    for item in (str(repo_root), str(backend_root)):
        if item not in sys.path:
            sys.path.insert(0, item)


def main() -> int:
    _bootstrap_import_path()

    from services.etl.connectivity_probe import probe_all_connectors  # noqa: WPS433

    results = probe_all_connectors()
    print(json.dumps(results, indent=2))

    failed = sum(1 for item in results.values() if str(item.get("status", "")).lower() == "failed")
    missing = sum(1 for item in results.values() if str(item.get("status", "")).lower() == "missing")
    print(f"\nSummary: total={len(results)} failed={failed} missing={missing}")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
