#!/usr/bin/env python3
"""
Local developer quality gate for CarePath.

Runs a consistent set of checks so developers can quickly verify that
frontend/backend contracts and build pipelines are healthy before pushing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class StepResult:
    name: str
    command: list[str]
    cwd: str
    returncode: int
    ok: bool


def _npm_command() -> str:
    return "npm.cmd" if os.name == "nt" else "npm"


def _run_step(name: str, command: list[str], cwd: Path, *, env: dict[str, str] | None = None) -> StepResult:
    print(f"\n=== {name} ===")
    print(f"cwd: {cwd}")
    print(f"cmd: {' '.join(command)}")
    completed = subprocess.run(command, cwd=str(cwd), check=False, env=env)
    ok = completed.returncode == 0
    if ok:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name} (exit={completed.returncode})")
    return StepResult(
        name=name,
        command=command,
        cwd=str(cwd),
        returncode=int(completed.returncode),
        ok=ok,
    )


def _wait_for_health(api_root: str, timeout_seconds: int = 60) -> bool:
    target = f"{api_root.rstrip('/')}/health"
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(target, timeout=2) as response:
                if int(response.status) == 200:
                    return True
        except urllib.error.URLError:
            pass
        except Exception:
            pass
        time.sleep(1)
    return False


def _start_managed_backend(repo_root: Path, python: str, port: int) -> tuple[subprocess.Popen[bytes], str]:
    api_root = f"http://127.0.0.1:{port}"
    command = [
        python,
        "-m",
        "uvicorn",
        "main:app",
        "--app-dir",
        "backend",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    process = subprocess.Popen(
        command,
        cwd=str(repo_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not _wait_for_health(api_root, timeout_seconds=60):
        process.terminate()
        process.wait(timeout=10)
        raise RuntimeError(f"Managed backend failed to become healthy at {api_root}")
    return process, api_root


def _preflight_checks() -> tuple[bool, list[str]]:
    issues: list[str] = []
    if not shutil.which(sys.executable):
        issues.append("Python executable was not found.")
    if not shutil.which(_npm_command()):
        issues.append("npm is required but was not found in PATH.")
    return (len(issues) == 0, issues)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local development quality checks.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Also run live API smoke verifier (requires backend running).",
    )
    parser.add_argument(
        "--smoke-managed-port",
        type=int,
        default=8010,
        help="Port for managed backend process when running --smoke without CAREPATH_API_ROOT.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first failing step.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable summary.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    frontend_root = repo_root / "frontend"
    python = sys.executable
    npm = _npm_command()

    ok, issues = _preflight_checks()
    if not ok:
        summary = {
            "ok": False,
            "reason": "preflight_failed",
            "issues": issues,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("Preflight checks failed:")
            for issue in issues:
                print(f"- {issue}")
        return 1

    steps: list[tuple[str, list[str], Path, dict[str, str] | None]] = [
        (
            "API contract drift",
            [python, "scripts/runtime/audit_api_contract_drift.py", "--json"],
            repo_root,
            None,
        ),
        (
            "Backend tests",
            [python, "-m", "pytest", "backend/tests", "-q"],
            repo_root,
            None,
        ),
        (
            "Frontend tests",
            [npm, "run", "test:run"],
            frontend_root,
            None,
        ),
        (
            "Frontend lint",
            [npm, "run", "lint"],
            frontend_root,
            None,
        ),
        (
            "Frontend build",
            [npm, "run", "build"],
            frontend_root,
            None,
        ),
    ]

    if args.smoke:
        smoke_command = [python, "scripts/test_endpoints.py", "--json"]
        steps.append(("Live API smoke verifier", smoke_command, repo_root, None))

    managed_backend_process: subprocess.Popen[bytes] | None = None
    managed_backend_root = ""

    try:
        results: list[StepResult] = []
        for name, command, cwd, env in steps:
            step_env = env
            if (
                args.smoke
                and name == "Live API smoke verifier"
                and not os.getenv("CAREPATH_API_ROOT", "").strip()
                and managed_backend_process is None
            ):
                try:
                    managed_backend_process, managed_backend_root = _start_managed_backend(
                        repo_root=repo_root,
                        python=python,
                        port=max(1, int(args.smoke_managed_port)),
                    )
                    print(f"\nManaged backend started for smoke checks: {managed_backend_root}")
                except Exception as exc:
                    print(f"\n[FAIL] Unable to start managed backend for smoke checks: {exc}")
                    return 1

                step_env = dict(os.environ)
                step_env["CAREPATH_API_ROOT"] = managed_backend_root

            result = _run_step(name, command, cwd, env=step_env)
            results.append(result)
            if (not result.ok) and args.fail_fast:
                break
    finally:
        if managed_backend_process is not None:
            managed_backend_process.terminate()
            try:
                managed_backend_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                managed_backend_process.kill()

    failed = [item for item in results if not item.ok]
    summary = {
        "ok": len(failed) == 0,
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "steps": [asdict(item) for item in results],
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("\n=== Summary ===")
        print(f"passed={summary['passed']} failed={summary['failed']} total={summary['total']}")

    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
