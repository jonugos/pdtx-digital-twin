"""FHIR sandbox connector for adaptive outcome ingestion contract testing.

Usage:
  python fhir_sandbox_connector.py --resource Observation --out data/fhir/observation.csv
  python fhir_sandbox_connector.py --resource Patient --count 50 --out data/fhir/patients.json
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

DEFAULT_FHIR_BASE_URLS = [
    "https://hapi.fhir.org/baseR4",
    "https://server.fire.ly/r4",
    "https://r4.smarthealthit.org",
]
DEFAULT_FHIR_BASE_URL = DEFAULT_FHIR_BASE_URLS[0]


def _request_headers(token: Optional[str]) -> Dict[str, str]:
    headers = {"Accept": "application/fhir+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _candidate_base_urls(base_url: Optional[str]) -> List[str]:
    candidates: List[str] = []
    if base_url and base_url.strip():
        candidates.append(base_url.strip())
    candidates.extend(DEFAULT_FHIR_BASE_URLS)

    deduped: List[str] = []
    seen = set()
    for item in candidates:
        normalized = item.rstrip("/")
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def fetch_fhir_bundle(
    *,
    base_url: Optional[str] = DEFAULT_FHIR_BASE_URL,
    resource_type: str = "Observation",
    count: int = 100,
    token: Optional[str] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Fetch FHIR R4 Bundle with failover across public sandbox endpoints."""
    headers = _request_headers(token)
    errors: List[str] = []

    for candidate in _candidate_base_urls(base_url):
        url = f"{candidate}/{resource_type}"
        try:
            response = requests.get(url, params={"_count": count}, headers=headers, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("FHIR response must be a JSON object")
            if payload.get("resourceType") != "Bundle":
                raise ValueError(f"FHIR response resourceType must be Bundle, got {payload.get('resourceType')!r}")
            return payload
        except Exception as exc:  # pragma: no cover - explicit for runtime resilience
            errors.append(f"{candidate}: {exc}")

    raise RuntimeError("Unable to fetch FHIR bundle from any configured endpoint: " + " | ".join(errors))


def probe_fhir_metadata(base_url: Optional[str] = DEFAULT_FHIR_BASE_URL, timeout: int = 15) -> Dict[str, Any]:
    """Probe a FHIR server capability statement endpoint."""
    headers = _request_headers(token=None)
    errors: List[str] = []

    for candidate in _candidate_base_urls(base_url):
        url = f"{candidate}/metadata"
        start = time.perf_counter()
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Metadata payload must be a JSON object")
            if payload.get("resourceType") != "CapabilityStatement":
                raise ValueError(
                    f"Expected CapabilityStatement, got {payload.get('resourceType')!r}"
                )
            return {
                "status": "ok",
                "base_url": candidate,
                "fhir_version": payload.get("fhirVersion"),
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }
        except Exception as exc:  # pragma: no cover - runtime telemetry path
            errors.append(f"{candidate}: {exc}")

    return {
        "status": "failed",
        "base_url": base_url,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "error": " | ".join(errors),
    }


def extract_outcome_rows(bundle: Dict[str, Any], resource_type: str) -> List[Dict[str, Any]]:
    """Extract contract rows from Bundle entries for integration checks."""
    entries = bundle.get("entry", [])
    rows: List[Dict[str, Any]] = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource", {})
        if not isinstance(resource, dict):
            continue
        if resource.get("resourceType") != resource_type:
            continue

        if resource_type == "Observation":
            code_block = resource.get("code", {}) or {}
            coding = (code_block.get("coding") or [{}])[0]
            subject_ref = (resource.get("subject") or {}).get("reference")
            value_qty = resource.get("valueQuantity") or {}
            rows.append(
                {
                    "resource_type": "Observation",
                    "resource_id": resource.get("id"),
                    "subject_id": _reference_id(subject_ref),
                    "code": coding.get("code"),
                    "display": coding.get("display"),
                    "status": resource.get("status"),
                    "effective_datetime": resource.get("effectiveDateTime"),
                    "value_numeric": value_qty.get("value"),
                    "unit": value_qty.get("unit"),
                }
            )
            continue

        rows.append(
            {
                "resource_type": resource_type,
                "resource_id": resource.get("id"),
                "subject_id": _reference_id((resource.get("subject") or {}).get("reference")),
                "status": resource.get("status"),
                "effective_datetime": resource.get("effectiveDateTime"),
                "value_numeric": None,
                "unit": None,
                "code": None,
                "display": None,
            }
        )

    return rows


def save_rows(rows: List[Dict[str, Any]], out_path: str) -> None:
    """Persist rows as CSV or JSON based on extension."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if out_path.endswith(".csv"):
        pd.DataFrame(rows).to_csv(out_path, index=False)
    else:
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)


def _reference_id(reference: Optional[str]) -> Optional[str]:
    if not reference:
        return None
    if "/" in reference:
        return reference.split("/")[-1]
    return reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=DEFAULT_FHIR_BASE_URL, help="FHIR server base URL")
    parser.add_argument("--resource", default="Observation", help="FHIR resource type")
    parser.add_argument("--count", type=int, default=100, help="FHIR _count parameter")
    parser.add_argument("--token", default=None, help="Optional Bearer token for SMART launches")
    parser.add_argument("--out", required=True, help="Output file path (.csv or .json)")
    args = parser.parse_args()

    print(f"Fetching FHIR {args.resource} bundle from {args.base_url}...")
    bundle = fetch_fhir_bundle(
        base_url=args.base_url,
        resource_type=args.resource,
        count=args.count,
        token=args.token,
    )
    rows = extract_outcome_rows(bundle, resource_type=args.resource)
    save_rows(rows, args.out)
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
