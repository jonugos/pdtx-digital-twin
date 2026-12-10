"""
Audit frontend/backend API contract drift.

This script scans frontend source files for API paths used in runtime calls and
compares them against backend OpenAPI paths generated from the current app.

By default, legacy `/api/v1/*` references are treated as optional compatibility
paths and do not fail the contract check unless `--enforce-legacy` is passed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable


FULL_API_PATH_RE = re.compile(r"""["'](/api/v\d+/[A-Za-z0-9._/{\-}]+(?:\?[A-Za-z0-9._=&\-]+)?)["']""")
ROOTLESS_API_PATH_RE = re.compile(
    r"""["'](/(?:dashboard|learning|simulation|bayesian|digital-twin|ops-twin|system)/[A-Za-z0-9._/{\-}]+(?:\?[A-Za-z0-9._=&\-]+)?)["']"""
)
SKIP_DIR_NAMES = {"__tests__", "__mocks__", "__snapshots__"}


def _normalize_path(path: str) -> str:
    base = path.split("?", 1)[0].strip()
    if not base.startswith("/"):
        base = f"/{base}"
    if base != "/":
        base = base.rstrip("/")
    return base


def _iter_frontend_files(frontend_src: Path) -> Iterable[Path]:
    for pattern in ("*.ts", "*.tsx", "*.js", "*.jsx"):
        for candidate in frontend_src.rglob(pattern):
            if any(part in SKIP_DIR_NAMES for part in candidate.parts):
                continue
            if candidate.name.endswith((".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx")):
                continue
            yield candidate


def collect_frontend_expected_paths(frontend_src: Path, *, include_legacy: bool) -> set[str]:
    expected: set[str] = set()
    for file_path in _iter_frontend_files(frontend_src):
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = file_path.read_text(encoding="utf-8", errors="ignore")

        for raw in FULL_API_PATH_RE.findall(text):
            expected.add(_normalize_path(raw))

        for raw in ROOTLESS_API_PATH_RE.findall(text):
            expected.add(_normalize_path(f"/api/v2{raw}"))

    if include_legacy:
        return expected
    return {path for path in expected if not path.startswith("/api/v1/")}


def load_backend_openapi_paths(repo_root: Path) -> set[str]:
    backend_root = repo_root / "backend"
    if str(backend_root) not in sys.path:
        sys.path.insert(0, str(backend_root))

    from main import app  # type: ignore

    openapi_payload = app.openapi()
    openapi_paths = openapi_payload.get("paths", {})
    if not isinstance(openapi_paths, dict):
        return set()
    return {_normalize_path(path) for path in openapi_paths.keys()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit frontend/backend API contract drift.")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    parser.add_argument(
        "--enforce-legacy",
        action="store_true",
        help="Treat `/api/v1/*` frontend references as required backend contract paths.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    frontend_src = repo_root / "frontend" / "src"

    frontend_paths = collect_frontend_expected_paths(frontend_src, include_legacy=args.enforce_legacy)
    backend_paths = load_backend_openapi_paths(repo_root)

    missing_in_backend = sorted(path for path in frontend_paths if path not in backend_paths)

    result = {
        "frontend_paths_count": len(frontend_paths),
        "backend_paths_count": len(backend_paths),
        "enforce_legacy": args.enforce_legacy,
        "missing_in_backend_count": len(missing_in_backend),
        "missing_in_backend": missing_in_backend,
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("API contract drift audit")
        print(f"- frontend paths scanned: {result['frontend_paths_count']}")
        print(f"- backend OpenAPI paths:   {result['backend_paths_count']}")
        if missing_in_backend:
            print(f"- missing in backend:      {len(missing_in_backend)}")
            for path in missing_in_backend:
                print(f"  - {path}")
        else:
            print("- missing in backend:      0")
            print("Contract check passed.")

    return 1 if missing_in_backend else 0


if __name__ == "__main__":
    raise SystemExit(main())
