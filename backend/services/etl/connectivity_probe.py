"""
Live connector API probes for ingestion telemetry.

This module performs lightweight runtime checks against external APIs used by
the ETL layer. Probes are intentionally read-only and low-volume.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

import requests

from .config import DATASETS


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_domain(value: str) -> str:
    normalized = value.strip()
    if normalized.startswith("http://"):
        normalized = normalized[len("http://"):]
    if normalized.startswith("https://"):
        normalized = normalized[len("https://"):]
    return normalized.split("/", 1)[0]


def _normalize_indicator_code(value: str) -> str:
    normalized = value.strip()
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    normalized = normalized.replace(" ", "_")
    return normalized.upper()


def _build_probe_result(
    *,
    status: str,
    endpoint: str | None = None,
    latency_ms: float | None = None,
    detail: str | None = None,
    error: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "status": status,
        "checked_at": _utc_now_iso(),
        "endpoint": endpoint,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "detail": detail,
        "error": error,
    }
    if extra:
        payload.update(dict(extra))
    return payload


def _timed_get_json(
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: int = 20,
) -> tuple[Any, float]:
    start = time.perf_counter()
    response = requests.get(url, params=params, headers=headers, timeout=timeout)
    latency_ms = (time.perf_counter() - start) * 1000.0
    response.raise_for_status()
    return response.json(), latency_ms


def _probe_socrata(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    dataset_id = str(cfg.get("dataset_id") or os.getenv("SOCRATA_DATASET_ID", "")).strip()
    if not dataset_id:
        return _build_probe_result(
            status="missing",
            detail="Missing SOCRATA_DATASET_ID configuration.",
        )

    domain = str(cfg.get("url") or cfg.get("domain") or "data.cdc.gov")
    base_domain = _normalize_domain(domain)
    endpoint = f"https://{base_domain}/resource/{dataset_id}.json"

    headers = {}
    app_token = str(cfg.get("app_token") or os.getenv("SOCRATA_APP_TOKEN", "")).strip()
    if app_token:
        headers["X-App-Token"] = app_token

    try:
        payload, latency_ms = _timed_get_json(endpoint, params={"$limit": 1}, headers=headers, timeout=25)
        if not isinstance(payload, list):
            return _build_probe_result(
                status="failed",
                endpoint=endpoint,
                latency_ms=latency_ms,
                detail="Socrata payload was not a row array.",
            )
        return _build_probe_result(
            status="ok",
            endpoint=endpoint,
            latency_ms=latency_ms,
            detail=f"Socrata endpoint reachable ({len(payload)} sample rows).",
            extra={"sample_rows": len(payload)},
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=endpoint, error=str(exc))


def _probe_eurostat(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    codes = cfg.get("codes") or []
    if not isinstance(codes, list) or not codes:
        return _build_probe_result(status="missing", detail="No Eurostat dataset codes configured.")

    code = str(codes[0]).strip()
    if not code:
        return _build_probe_result(status="missing", detail="Eurostat dataset code is empty.")

    base_url = str(cfg.get("url") or "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data").rstrip("/")
    endpoint = f"{base_url}/{code}"
    params: Dict[str, Any] = {"format": "JSON"}
    countries = cfg.get("countries")
    if isinstance(countries, list) and countries:
        params["geo"] = str(countries[0])

    try:
        payload, latency_ms = _timed_get_json(endpoint, params=params, timeout=30)
        value_block = payload.get("value") if isinstance(payload, dict) else None
        has_values = isinstance(value_block, dict) and len(value_block) > 0
        detail = "Eurostat API reachable with value payload." if has_values else "Eurostat API reachable (no values in filtered sample)."
        return _build_probe_result(
            status="ok",
            endpoint=endpoint,
            latency_ms=latency_ms,
            detail=detail,
            extra={"has_values": has_values, "dataset_code": code},
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=endpoint, error=str(exc), extra={"dataset_code": code})


def _probe_world_bank_health(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    countries = cfg.get("countries") or []
    indicators = cfg.get("indicators") or []
    if not isinstance(countries, list) or not countries:
        return _build_probe_result(status="missing", detail="No World Bank countries configured.")
    if not isinstance(indicators, list) or not indicators:
        return _build_probe_result(status="missing", detail="No World Bank indicators configured.")

    country = str(countries[0]).strip().upper()
    indicator = str(indicators[0]).strip().upper()
    if not country or not indicator:
        return _build_probe_result(status="missing", detail="World Bank country/indicator configuration is empty.")

    base_url = str(cfg.get("url") or "https://api.worldbank.org/v2").rstrip("/")
    endpoint = f"{base_url}/country/{country}/indicator/{indicator}"
    params = {"format": "json", "per_page": 1, "mrv": 1}
    try:
        payload, latency_ms = _timed_get_json(endpoint, params=params, timeout=30)
        has_rows = (
            isinstance(payload, list)
            and len(payload) >= 2
            and isinstance(payload[1], list)
            and len(payload[1]) > 0
        )
        detail = "World Bank indicator endpoint reachable with sample rows." if has_rows else "World Bank endpoint reachable (empty sample payload)."
        return _build_probe_result(
            status="ok",
            endpoint=endpoint,
            latency_ms=latency_ms,
            detail=detail,
            extra={"country": country, "indicator": indicator, "has_values": has_rows},
        )
    except Exception as exc:
        return _build_probe_result(
            status="failed",
            endpoint=endpoint,
            error=str(exc),
            extra={"country": country, "indicator": indicator},
        )


def _probe_ons_dataset(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    profiles_raw = cfg.get("profiles")
    configured_profiles: list[dict[str, Any]] = []
    if isinstance(profiles_raw, list):
        configured_profiles = [profile for profile in profiles_raw if isinstance(profile, dict)]

    profile_summaries: list[str] = []
    dataset_id = ""
    edition = ""
    if configured_profiles:
        for profile in configured_profiles:
            profile_dataset = str(profile.get("dataset_id", "")).strip()
            profile_edition = str(profile.get("edition", "time-series")).strip() or "time-series"
            if profile_dataset:
                profile_summaries.append(f"{profile_dataset}:{profile_edition}")
                if not dataset_id:
                    dataset_id = profile_dataset
                    edition = profile_edition

    if not dataset_id:
        dataset_id = str(cfg.get("dataset_id") or os.getenv("ONS_DATASET_ID", "")).strip()
        edition = str(cfg.get("edition") or os.getenv("ONS_EDITION", "time-series")).strip() or "time-series"

    if not dataset_id:
        return _build_probe_result(status="missing", detail="Missing ONS_DATASET_ID configuration.")

    base_url = str(cfg.get("url") or "https://api.beta.ons.gov.uk/v1").rstrip("/")
    endpoint = f"{base_url}/datasets/{dataset_id}/editions/{edition}"

    try:
        payload, latency_ms = _timed_get_json(endpoint, timeout=30)
        latest_version = ""
        if isinstance(payload, dict):
            latest_link = payload.get("links", {}).get("latest_version", {})
            latest_version = str(latest_link.get("id", "")).strip()
            if not latest_version:
                href = str(latest_link.get("href", "")).strip()
                if "/versions/" in href:
                    latest_version = href.rsplit("/versions/", 1)[-1].strip().strip("/")

        profile_count = len(profile_summaries) if profile_summaries else 1
        if latest_version:
            detail = f"ONS dataset edition reachable (latest version {latest_version}; profiles {profile_count})."
        else:
            detail = f"ONS dataset edition reachable (profiles {profile_count})."

        return _build_probe_result(
            status="ok",
            endpoint=endpoint,
            latency_ms=latency_ms,
            detail=detail,
            extra={
                "dataset_id": dataset_id,
                "edition": edition,
                "latest_version": latest_version or None,
                "profile_count": profile_count,
                "profiles": profile_summaries or [f"{dataset_id}:{edition}"],
            },
        )
    except Exception as exc:
        return _build_probe_result(
            status="failed",
            endpoint=endpoint,
            error=str(exc),
            extra={
                "dataset_id": dataset_id,
                "edition": edition,
                "profile_count": len(profile_summaries) if profile_summaries else 1,
                "profiles": profile_summaries or [f"{dataset_id}:{edition}"],
            },
        )


def _probe_who_gho(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    indicators = cfg.get("indicators") or []
    if not isinstance(indicators, list) or not indicators:
        return _build_probe_result(status="missing", detail="No WHO indicators configured.")

    indicator = _normalize_indicator_code(str(indicators[0]))
    endpoint = f"https://ghoapi.azureedge.net/api/{indicator}"
    try:
        payload, latency_ms = _timed_get_json(endpoint, params={"$top": 1}, timeout=25)
        values = payload.get("value") if isinstance(payload, dict) else None
        value_count = len(values) if isinstance(values, list) else 0
        return _build_probe_result(
            status="ok",
            endpoint=endpoint,
            latency_ms=latency_ms,
            detail=f"WHO API reachable for indicator {indicator}.",
            extra={"indicator": indicator, "sample_rows": value_count},
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=endpoint, error=str(exc), extra={"indicator": indicator})


def _probe_fhir_sandbox(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    base_url = str(cfg.get("url") or os.getenv("FHIR_SANDBOX_BASE_URL", "")).strip()
    if not base_url:
        return _build_probe_result(status="missing", detail="FHIR base URL is not configured.")

    endpoint = f"{base_url.rstrip('/')}/metadata"
    try:
        start = time.perf_counter()
        response = requests.get(endpoint, headers={"Accept": "application/fhir+json"}, timeout=20)
        latency_ms = (time.perf_counter() - start) * 1000.0
        response.raise_for_status()
        try:
            payload = response.json()
        except Exception:
            payload = {}
        fhir_version = payload.get("fhirVersion") if isinstance(payload, dict) else None
        status = "ok"
        detail = (
            f"FHIR metadata reachable (version {fhir_version})."
            if fhir_version
            else "FHIR metadata reachable."
        )
        error = None
    except Exception as exc:
        latency_ms = None
        status = "failed"
        detail = "FHIR metadata endpoint check failed."
        fhir_version = None
        error = str(exc)

    return _build_probe_result(
        status=status,
        endpoint=endpoint,
        latency_ms=latency_ms,
        detail=detail,
        error=error,
        extra={"fhir_version": fhir_version},
    )


def _probe_gbd(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    export_url = str(cfg.get("export_url") or os.getenv("GBD_EXPORT_URL", "")).strip()
    if export_url:
        try:
            start = time.perf_counter()
            response = requests.get(export_url, stream=True, timeout=30)
            latency_ms = (time.perf_counter() - start) * 1000.0
            response.raise_for_status()
            return _build_probe_result(
                status="ok",
                endpoint=export_url,
                latency_ms=latency_ms,
                detail="GBD export URL reachable.",
                extra={"ingestion_ready": True},
            )
        except Exception as exc:
            return _build_probe_result(status="failed", endpoint=export_url, error=str(exc))

    portal_url = str(cfg.get("url") or "https://vizhub.healthdata.org/gbd-compare").strip()
    if not portal_url:
        return _build_probe_result(
            status="missing",
            detail="GBD connector URL is not configured.",
        )

    try:
        start = time.perf_counter()
        response = requests.get(portal_url, timeout=20, allow_redirects=True)
        latency_ms = (time.perf_counter() - start) * 1000.0
        response.raise_for_status()
        return _build_probe_result(
            status="ok",
            endpoint=portal_url,
            latency_ms=latency_ms,
            detail="GBD portal reachable. Configure GBD_EXPORT_URL for runtime ingestion.",
            extra={"ingestion_ready": False},
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=portal_url, error=str(exc))


def _probe_synthea(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    configured_path = str(cfg.get("path") or os.getenv("SYNTHEA_PATH", "~/synthea"))
    expanded = Path(configured_path).expanduser()
    if expanded.exists():
        return _build_probe_result(
            status="ok",
            endpoint=str(expanded),
            detail="Synthea path is present for local generation.",
        )

    configured_seed = str(cfg.get("fallback_seed") or os.getenv("SYNTHEA_FALLBACK_SEED", "")).strip()
    repo_root = Path(__file__).resolve().parents[3]
    candidate_seeds = [
        Path(configured_seed).expanduser() if configured_seed else None,
        repo_root / "data" / "raw" / "synthetic_cohort.csv",
        repo_root / "data" / "synthetic_cohort.csv",
    ]
    for fallback_seed in candidate_seeds:
        if fallback_seed and fallback_seed.exists():
            return _build_probe_result(
                status="ok",
                endpoint=str(fallback_seed),
                detail="Bundled synthetic cohort seed dataset is available.",
                extra={"fallback_seed": str(fallback_seed), "ingestion_ready": True},
            )

    # DataIngester always has an embedded fallback cohort when file seeds are absent.
    return _build_probe_result(
        status="ok",
        endpoint="embedded://synthea_fallback_seed",
        detail="Embedded synthetic cohort seed is available; local Synthea runtime is optional.",
        extra={"fallback_seed": "embedded://synthea_fallback_seed", "ingestion_ready": True},
    )


def _probe_nhs_wlmds(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    source_url = str(cfg.get("url") or os.getenv("NHS_WLMDS_URL", "")).strip()
    if not source_url:
        return _build_probe_result(status="missing", detail="Missing NHS_WLMDS_URL configuration.")

    try:
        start = time.perf_counter()
        response = requests.get(source_url, stream=True, timeout=30)
        latency_ms = (time.perf_counter() - start) * 1000.0
        response.raise_for_status()

        header_line = ""
        for chunk in response.iter_lines(decode_unicode=True):
            line = str(chunk or "").strip()
            if line:
                header_line = line
                break
        response.close()

        has_csv_header = "," in header_line
        detail = "NHS WLMDS endpoint reachable with CSV-like header." if has_csv_header else "NHS WLMDS endpoint reachable."
        return _build_probe_result(
            status="ok",
            endpoint=source_url,
            latency_ms=latency_ms,
            detail=detail,
            extra={"has_csv_header": has_csv_header, "header_preview": header_line[:160] if header_line else None},
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=source_url, error=str(exc))


def _probe_nhs_england_attachment_feed(cfg: Mapping[str, Any], *, fallback_pattern: str) -> Dict[str, Any]:
    page_url = str(cfg.get("page_url") or "").strip()
    if not page_url:
        return _build_probe_result(status="missing", detail="Missing page_url configuration for NHS England attachment feed.")

    label_pattern = str(cfg.get("label_pattern") or fallback_pattern).strip() or fallback_pattern
    try:
        from scripts.data_connectors.nhs_england_stats_connector import fetch_latest_csv_attachment
    except ImportError:
        return _build_probe_result(status="failed", endpoint=page_url, error="NHS England attachment connector is unavailable.")

    try:
        start = time.perf_counter()
        dataframe, attachment_url, attachment_label = fetch_latest_csv_attachment(
            page_url,
            label_pattern=label_pattern,
            timeout=30,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        return _build_probe_result(
            status="ok",
            endpoint=attachment_url,
            latency_ms=latency_ms,
            detail=f"Resolved latest attachment: {attachment_label}",
            extra={
                "page_url": page_url,
                "attachment_label": attachment_label,
                "sample_rows": int(len(dataframe.index)),
            },
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=page_url, error=str(exc))


def _probe_bpi_challenge(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    local_path = str(cfg.get("path") or "").strip()
    if local_path:
        expanded = Path(local_path).expanduser()
        if expanded.exists():
            return _build_probe_result(
                status="ok",
                endpoint=str(expanded),
                detail="BPI local file path is present.",
                extra={"source_mode": "local_file"},
            )
        return _build_probe_result(
            status="missing",
            endpoint=str(expanded),
            detail="Configured BPI local path does not exist.",
        )

    source_url = str(cfg.get("url") or os.getenv("BPI_CHALLENGE_URL", "")).strip()
    if not source_url:
        return _build_probe_result(
            status="missing",
            detail="Set BPI_CHALLENGE_URL or BPI_CHALLENGE_PATH for BPI ingestion.",
        )

    try:
        start = time.perf_counter()
        response = requests.get(source_url, stream=True, timeout=30, allow_redirects=True)
        latency_ms = (time.perf_counter() - start) * 1000.0
        response.raise_for_status()
        content_type = str(response.headers.get("Content-Type", "")).strip() or None
        content_length_raw = response.headers.get("Content-Length")
        content_length = int(content_length_raw) if str(content_length_raw or "").isdigit() else None
        response.close()
        return _build_probe_result(
            status="ok",
            endpoint=source_url,
            latency_ms=latency_ms,
            detail="BPI source endpoint reachable.",
            extra={
                "source_mode": "remote_url",
                "content_type": content_type,
                "content_length_bytes": content_length,
            },
        )
    except Exception as exc:
        return _build_probe_result(status="failed", endpoint=source_url, error=str(exc))


def probe_connector(source_key: str, dataset_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Run a single connector probe and return a normalized payload."""
    enabled = bool(dataset_config.get("enabled", True))
    if not enabled:
        return _build_probe_result(status="disabled", detail="Connector disabled in DATASETS config.")

    if source_key == "socrata":
        return _probe_socrata(dataset_config)
    if source_key == "eurostat":
        return _probe_eurostat(dataset_config)
    if source_key == "who_gho":
        return _probe_who_gho(dataset_config)
    if source_key == "world_bank_health_expenditure":
        return _probe_world_bank_health(dataset_config)
    if source_key == "ons_dataset_api":
        return _probe_ons_dataset(dataset_config)
    if source_key == "fhir_sandbox":
        return _probe_fhir_sandbox(dataset_config)
    if source_key == "gbd":
        return _probe_gbd(dataset_config)
    if source_key == "synthea":
        return _probe_synthea(dataset_config)
    if source_key == "nhs_wlmds":
        return _probe_nhs_wlmds(dataset_config)
    if source_key == "nhs_ae_monthly":
        return _probe_nhs_england_attachment_feed(dataset_config, fallback_pattern=r"Monthly A&E .*CSV")
    if source_key == "nhs_iucadc":
        return _probe_nhs_england_attachment_feed(dataset_config, fallback_pattern=r"Aggregated IUC ADC Provisional Raw Data .*CSV")
    if source_key == "bpi_challenge":
        return _probe_bpi_challenge(dataset_config)

    return _build_probe_result(status="n/a", detail=f"No probe implemented for source_key={source_key}.")


def probe_all_connectors(datasets: Mapping[str, Mapping[str, Any]] | None = None) -> Dict[str, Dict[str, Any]]:
    """Run probes for all configured datasets."""
    active = datasets or DATASETS
    return {source_key: probe_connector(source_key, cfg) for source_key, cfg in active.items()}
