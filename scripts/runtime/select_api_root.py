#!/usr/bin/env python3
"""
Select the best local CarePath backend API root by contract score.

Usage:
  python scripts/runtime/select_api_root.py --json
  python scripts/runtime/select_api_root.py --print-root
  python scripts/runtime/select_api_root.py --print-api-base
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass


REQUIRED_V3_PATHS = [
    "/api/v3/system/manifest",
    "/api/v3/evidence/registry",
    "/api/v3/twin/icb-profiles",
    "/api/v3/twin/assimilate",
    "/api/v3/simulation/run",
    "/api/v3/learning/evaluate",
    "/api/v3/control/route-patient",
    "/api/v3/optimize/pareto",
    "/api/v3/governance/ope-gate",
    "/api/v3/governance/ledger",
    "/api/v3/benchmarks/publication-results",
]

DEFAULT_CANDIDATES = [
    "http://localhost:8010",
    "http://localhost:8020",
    "http://localhost:8000",
]
MIN_REQUIRED_V3_SCORE = 1


@dataclass
class CandidateScore:
    root: str
    healthy: bool
    openapi_available: bool
    score: int
    required_total: int
    missing_paths: list[str]
    error: str | None = None


def _request_json(url: str, timeout: int = 4) -> tuple[int, dict]:
    request = urllib.request.Request(url=url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(response.status)
            raw = response.read().decode("utf-8")
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return status, payload
            return status, {"_value": payload}
    except urllib.error.HTTPError as error:
        return int(error.code), {}
    except Exception:
        return -1, {}


def _score_candidate(root: str) -> CandidateScore:
    normalized = root.rstrip("/")
    health_status, health_payload = _request_json(f"{normalized}/health", timeout=3)
    healthy = health_status == 200 and str(health_payload.get("status", "")).lower() == "healthy"
    if not healthy:
        return CandidateScore(
            root=normalized,
            healthy=False,
            openapi_available=False,
            score=-1,
            required_total=len(REQUIRED_V3_PATHS),
            missing_paths=REQUIRED_V3_PATHS[:],
            error="health check failed",
        )

    openapi_status, openapi_payload = _request_json(f"{normalized}/openapi.json", timeout=5)
    if openapi_status != 200:
        return CandidateScore(
            root=normalized,
            healthy=True,
            openapi_available=False,
            score=0,
            required_total=len(REQUIRED_V3_PATHS),
            missing_paths=REQUIRED_V3_PATHS[:],
            error=f"openapi unavailable (status={openapi_status})",
        )

    paths_raw = openapi_payload.get("paths")
    if not isinstance(paths_raw, dict):
        return CandidateScore(
            root=normalized,
            healthy=True,
            openapi_available=False,
            score=0,
            required_total=len(REQUIRED_V3_PATHS),
            missing_paths=REQUIRED_V3_PATHS[:],
            error="openapi payload missing paths object",
        )

    path_set = set(str(path) for path in paths_raw.keys())
    missing = [path for path in REQUIRED_V3_PATHS if path not in path_set]
    return CandidateScore(
        root=normalized,
        healthy=True,
        openapi_available=True,
        score=len(REQUIRED_V3_PATHS) - len(missing),
        required_total=len(REQUIRED_V3_PATHS),
        missing_paths=missing,
        error=None,
    )


def _candidate_roots() -> list[str]:
    configured = os.getenv("CAREPATH_API_CANDIDATES", "").strip()
    if configured:
        roots = [value.strip() for value in configured.split(",") if value.strip()]
        if roots:
            return roots
    return DEFAULT_CANDIDATES


def main() -> int:
    parser = argparse.ArgumentParser(description="Select best local CarePath backend API root")
    parser.add_argument("--json", action="store_true", help="Emit full JSON payload")
    parser.add_argument("--print-root", action="store_true", help="Print selected backend root only")
    parser.add_argument("--print-api-base", action="store_true", help="Print selected API base URL only")
    args = parser.parse_args()

    scores = [_score_candidate(root) for root in _candidate_roots()]
    ranked = sorted(
        scores,
        key=lambda item: (
            item.score,
            1 if item.openapi_available else 0,
            1 if item.healthy else 0,
        ),
        reverse=True,
    )
    best = ranked[0] if ranked else None

    if not best or best.score < MIN_REQUIRED_V3_SCORE:
        if args.json:
            print(
                json.dumps(
                    {
                        "selected_root": None,
                        "selected_api_base": None,
                        "min_required_score": MIN_REQUIRED_V3_SCORE,
                        "scores": [asdict(item) for item in ranked],
                    },
                    indent=2,
                )
            )
        return 1

    selected_api_base = f"{best.root}/api/v3"

    if args.print_root:
        print(best.root)
        return 0

    if args.print_api_base:
        print(selected_api_base)
        return 0

    if args.json:
        print(
            json.dumps(
                {
                    "selected_root": best.root,
                    "selected_api_base": selected_api_base,
                    "score": best.score,
                    "required_total": best.required_total,
                    "missing_paths": best.missing_paths,
                    "scores": [asdict(item) for item in ranked],
                },
                indent=2,
            )
        )
        return 0

    print(f"selected_root={best.root}")
    print(f"selected_api_base={selected_api_base}")
    print(f"score={best.score}/{best.required_total}")
    if best.missing_paths:
        print(f"missing_paths={','.join(best.missing_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
