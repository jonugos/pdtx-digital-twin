import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

__test__ = False

REQUIRED_V3_PATHS = [
    "/api/v3/system/manifest",
    "/api/v2/system/manifest",
    "/api/v3/evidence/registry",
    "/api/v3/twin/icb-profiles",
    "/api/v3/twin/assimilate",
    "/api/v3/twin/closed-loop-sync",
    "/api/v3/twin/patient-micro-twin",
    "/api/v3/simulation/run",
    "/api/v3/learning/evaluate",
    "/api/v3/control/route-patient",
    "/api/v3/optimize/pareto",
    "/api/v3/governance/ope-gate",
    "/api/v3/governance/ledger",
    "/api/v3/benchmarks/publication-results",
]


def get_candidate_roots() -> list[str]:
    explicit_root = os.getenv("CAREPATH_API_ROOT", "").strip()
    if explicit_root:
        return [explicit_root]
    return [
        "http://localhost:8010",
        "http://localhost:8020",
        "http://localhost:8000",
    ]


@dataclass
class CheckResult:
    name: str
    ok: bool
    status_code: Optional[int]
    detail: str
    payload: Optional[Dict[str, Any]] = None


def _request(
    method: str,
    url: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    form_body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
) -> tuple[int, str]:
    request_headers = dict(headers or {})
    data = None
    if json_body is not None:
        request_headers["Content-Type"] = "application/json"
        data = json.dumps(json_body).encode("utf-8")
    elif form_body is not None:
        request_headers["Content-Type"] = "application/x-www-form-urlencoded"
        data = urllib.parse.urlencode(form_body).encode("utf-8")

    req = urllib.request.Request(url=url, method=method, data=data, headers=request_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return int(response.status), body
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        return int(error.code), body
    except Exception as error:  # noqa: BLE001
        return -1, json.dumps({"detail": str(error)})


def _parse_json(body: str) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict):
        return payload
    return {"_value": payload}


def _health_probe(root: str) -> bool:
    status, body = _request("GET", f"{root.rstrip('/')}/health", timeout=5)
    if status != 200:
        return False
    payload = _parse_json(body)
    return bool(payload and payload.get("status") == "healthy")


def _v3_path_score(root: str) -> int:
    status, body = _request("GET", f"{root.rstrip('/')}/openapi.json", timeout=5)
    if status != 200:
        return -1
    payload = _parse_json(body)
    if not payload:
        return -1
    paths = payload.get("paths")
    if not isinstance(paths, dict):
        return -1
    path_set = set(paths.keys())
    return sum(1 for required in REQUIRED_V3_PATHS if required in path_set)


def resolve_base_url() -> str:
    explicit_root = os.getenv("CAREPATH_API_ROOT", "").strip()
    if explicit_root:
        return explicit_root.rstrip("/")

    seen: set[str] = set()
    best_root = ""
    best_score = -1
    for candidate in get_candidate_roots():
        root = candidate.rstrip("/")
        if not root or root in seen:
            continue
        seen.add(root)
        if not _health_probe(root):
            continue
        score = _v3_path_score(root)
        if score > best_score:
            best_root = root
            best_score = score
            if score == len(REQUIRED_V3_PATHS):
                break

    if best_root:
        return best_root
    raise RuntimeError(
        "Unable to find a healthy CarePath v3 backend (tried 8010/8020/8000)."
    )


def run_check(
    name: str,
    method: str,
    base_url: str,
    path: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    form_body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    expect_status: tuple[int, ...] = (200,),
    required_json_keys: Optional[list[str]] = None,
    timeout: int = 30,
) -> CheckResult:
    url = f"{base_url}{path}"
    status, body = _request(
        method,
        url,
        json_body=json_body,
        form_body=form_body,
        headers=headers,
        timeout=timeout,
    )
    payload = _parse_json(body)
    if status not in expect_status:
        failure_detail = f"Unexpected status {status}"
        if payload:
            payload_detail = payload.get("detail")
            if payload_detail:
                failure_detail = f"{failure_detail}: {payload_detail}"
        return CheckResult(name=name, ok=False, status_code=status, detail=failure_detail, payload=payload)

    if required_json_keys:
        if payload is None:
            return CheckResult(name=name, ok=False, status_code=status, detail="Response is not JSON", payload=None)
        missing = [key for key in required_json_keys if key not in payload]
        if missing:
            return CheckResult(
                name=name,
                ok=False,
                status_code=status,
                detail=f"Missing keys: {', '.join(missing)}",
                payload=payload,
            )

    return CheckResult(name=name, ok=True, status_code=status, detail="ok", payload=payload)


def print_check(result: CheckResult) -> None:
    marker = "PASS" if result.ok else "FAIL"
    code = result.status_code if result.status_code is not None else "n/a"
    print(f"[{marker}] {result.name} (status={code}) - {result.detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description="CarePath CE-C3T v3.5 API end-to-end smoke verifier")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Print JSON summary")
    args = parser.parse_args()

    started_at = time.time()
    base_url = resolve_base_url()
    print(f"Using backend: {base_url}")

    results: list[CheckResult] = [
        run_check("health", "GET", base_url, "/health", required_json_keys=["status", "version", "database"]),
        run_check("root", "GET", base_url, "/", required_json_keys=["version", "api_prefix", "system_manifest"]),
        run_check("openapi", "GET", base_url, "/openapi.json", required_json_keys=["openapi", "paths"]),
        run_check(
            "system.manifest.v3",
            "GET",
            base_url,
            "/api/v3/system/manifest",
            required_json_keys=["product", "runtime", "adaptive_ai", "active_routers", "data_surface"],
        ),
        run_check(
            "system.manifest.v2_alias",
            "GET",
            base_url,
            "/api/v2/system/manifest",
            required_json_keys=["product", "runtime", "data_surface"],
        ),
        run_check(
            "v3.evidence.registry",
            "GET",
            base_url,
            "/api/v3/evidence/registry",
            required_json_keys=["total_records", "records"],
        ),
        run_check(
            "v3.twin.icb_profiles",
            "GET",
            base_url,
            "/api/v3/twin/icb-profiles?limit=10",
            required_json_keys=[
                "icb_count",
                "icb_profiles",
                "imd_benchmarks",
                "wlmds_wait_bands",
                "mhsds_monthly_series",
            ],
        ),
        run_check(
            "v3.twin.assimilate",
            "POST",
            base_url,
            "/api/v3/twin/assimilate",
            json_body={"n_particles": 80, "seed": 42},
            required_json_keys=[
                "source",
                "n_particles",
                "steps",
                "latest_demand_multiplier",
                "one_step_caseload_mape_pct",
                "mean_nis",
            ],
            timeout=60,
        ),
        run_check(
            "v3.twin.closed_loop_sync",
            "POST",
            base_url,
            "/api/v3/twin/closed-loop-sync",
            json_body={"seed": 42, "n_epochs": 6, "n_particles": 50, "n_rollout_draws": 2},
            required_json_keys=[
                "seed",
                "n_epochs",
                "maturity_comparison",
                "bidirectional_epochs",
                "shadow_epochs",
                "model_epochs",
                "uncertainty_summary",
            ],
            timeout=60,
        ),
        run_check(
            "v3.twin.patient_micro_twin",
            "POST",
            base_url,
            "/api/v3/twin/patient-micro-twin",
            json_body={
                "patient_id": "MICRO-001",
                "phq9_baseline": 17.0,
                "imd_decile": 2,
                "digital_literacy": 0.34,
                "assigned_arm": "pdtx_guided",
                "weekly_phq9": [17.0, 16.5, 16.0],
                "weekly_iet_minutes": [55.0, 28.0, 14.0],
            },
            required_json_keys=[
                "patient_id",
                "failure_probability",
                "recommended_action",
                "weekly_trajectory",
                "counterfactual_actions",
            ],
            timeout=30,
        ),
        run_check(
            "v3.simulation.run",
            "POST",
            base_url,
            "/api/v3/simulation/run",
            json_body={
                "routing_mode": "ce_c3t_full",
                "annual_referrals": 600,
                "simulation_days": 120,
                "seed": 42,
            },
            required_json_keys=["adapter_key", "summary", "episodes_count"],
            timeout=60,
        ),
        run_check(
            "v3.learning.evaluate",
            "POST",
            base_url,
            "/api/v3/learning/evaluate",
            json_body={
                "n_referrals_obs": 500,
                "conformal_alpha": 0.10,
                "drift_jump_magnitude": 0.22,
                "seed": 42,
            },
            required_json_keys=[
                "split_counts",
                "causal_debiasing",
                "mondrian_conformal",
                "counterfactual_conformal_comparison",
                "gamma_sensitivity",
                "bocpd_drift",
            ],
            timeout=90,
        ),
        run_check(
            "v3.control.route_patient",
            "POST",
            base_url,
            "/api/v3/control/route-patient",
            json_body={
                "phq9_baseline": 15.0,
                "gad7_baseline": 13.0,
                "imd_decile": 2,
                "age": 42,
                "diagnosis": "Depression",
                "has_ltc": False,
                "digital_literacy": 0.36,
                "cbt_utilization": 0.88,
                "pwp_utilization": 0.76,
                "navigator_utilization": 0.58,
                "equity_mode_enabled": True,
            },
            required_json_keys=["patient", "chosen_arm", "propensities", "explanation"],
            timeout=60,
        ),
        run_check(
            "v3.governance.ledger",
            "GET",
            base_url,
            "/api/v3/governance/ledger",
            required_json_keys=["active_policy", "total_versions", "entries"],
        ),
        run_check(
            "v3.benchmarks.publication",
            "GET",
            base_url,
            "/api/v3/benchmarks/publication-results",
            required_json_keys=["source", "regimes"],
            timeout=90,
        ),
    ]

    failures = [result for result in results if not result.ok]

    for result in results:
        print_check(result)

    elapsed = round(time.time() - started_at, 2)
    summary = {
        "base_url": base_url,
        "elapsed_seconds": elapsed,
        "total_checks": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "failures": [
            {
                "name": failure.name,
                "status_code": failure.status_code,
                "detail": failure.detail,
            }
            for failure in failures
        ],
    }

    if args.json_output:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Summary: passed={summary['passed']} failed={summary['failed']} "
            f"checks={summary['total_checks']} elapsed={elapsed}s"
        )

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
