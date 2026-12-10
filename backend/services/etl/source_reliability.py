"""
Source reliability service for ETL/API ingestion monitoring.

Tracks source freshness, row deltas, and ingestion health metadata so the
adaptive twin can reason about data quality before learning updates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from database import models
from .config import (
    DATASETS,
    get_dataset_adaptive_role,
    get_dataset_live_update_mode,
    get_dataset_scientific_use,
    supports_adaptive_readiness_gate,
    summarize_dataset_roles,
)


class SourceReliabilityService:
    """Manage data source freshness and ingestion reliability metadata."""

    _EXPECTED_REFRESH_HOURS = {
        "socrata": 24,
        "eurostat": 72,
        "who_gho": 168,
        "world_bank_health_expenditure": 24 * 365,
        "ons_dataset_api": 24 * 30,
        "gbd": 24 * 30,
        "nhs_wlmds": 24 * 7,
        "nhs_ae_monthly": 24 * 31,
        "nhs_iucadc": 24 * 31,
        "bpi_challenge": 24 * 30,
        "synthea": 24,
        "fhir_sandbox": 24,
    }

    def __init__(self, db: Session):
        self.db = db

    def update_from_etl_result(
        self,
        *,
        source_key: str,
        result: Dict[str, Any],
        dataset_config: Optional[Dict[str, Any]] = None,
        schema_version: str = "1.0",
    ) -> Dict[str, Any]:
        """
        Upsert one source reliability row from a dataset ingestion result.
        """
        config = dataset_config or DATASETS.get(source_key, {})
        now = self._utcnow()
        status = str(result.get("status", "unknown"))
        row_count = self._to_int(result.get("rows"))
        issues = result.get("issues")
        issue_count = len(issues) if isinstance(issues, list) else 0

        row = (
            self.db.query(models.DataSourceHealth)
            .filter(models.DataSourceHealth.source_key == source_key)
            .first()
        )
        if not row:
            row = models.DataSourceHealth(source_key=source_key)
            self.db.add(row)

        previous_row_count = row.last_row_count
        row_delta = None
        if row_count is not None and previous_row_count is not None:
            row_delta = row_count - previous_row_count

        row.source_name = str(config.get("name", source_key))
        row.source_url = str(config.get("url", "")) if config.get("url") else None
        row.status = status
        row.schema_version = schema_version
        row.expected_refresh_hours = self._expected_refresh_hours(source_key, config)
        row.last_run_at = now
        row.issue_count = issue_count
        row.details = self._build_details(result, issue_count)

        if row_count is not None:
            row.previous_row_count = previous_row_count
            row.last_row_count = row_count
            row.row_delta = row_delta

        if status == "success":
            row.last_success_at = now
        elif status == "failed":
            row.last_failure_at = now

        lag_hours, freshness_status = self._freshness(
            last_success_at=row.last_success_at,
            expected_refresh_hours=row.expected_refresh_hours or 24,
            now=now,
        )
        row.freshness_lag_hours = lag_hours
        row.freshness_status = freshness_status

        self.db.commit()
        self.db.refresh(row)
        return self._serialize(row)

    def refresh_freshness(self) -> None:
        """Recalculate freshness lag/status for all sources."""
        now = self._utcnow()
        rows = self.db.query(models.DataSourceHealth).all()
        for row in rows:
            lag_hours, freshness_status = self._freshness(
                last_success_at=row.last_success_at,
                expected_refresh_hours=row.expected_refresh_hours or 24,
                now=now,
            )
            row.freshness_lag_hours = lag_hours
            row.freshness_status = freshness_status
        self.db.commit()

    def get_health_snapshot(self) -> Dict[str, Any]:
        """
        Return a full source reliability snapshot for dashboards.
        """
        self.refresh_freshness()
        rows = (
            self.db.query(models.DataSourceHealth)
            .order_by(models.DataSourceHealth.source_key.asc())
            .all()
        )
        rows_by_key = {row.source_key: row for row in rows}
        sources = []

        for source_key, cfg in DATASETS.items():
            existing_row = rows_by_key.get(source_key)
            if existing_row:
                sources.append(self._serialize(existing_row))
                continue

            sources.append(
                {
                    "source_key": source_key,
                    "source_name": str(cfg.get("name", source_key)),
                    "adaptive_role": get_dataset_adaptive_role(source_key),
                    "live_update_mode": get_dataset_live_update_mode(source_key),
                    "scientific_use": get_dataset_scientific_use(source_key),
                    "used_for_adaptive_gating": supports_adaptive_readiness_gate(source_key),
                    "status": "never_run",
                    "schema_version": "1.0",
                    "expected_refresh_hours": self._expected_refresh_hours(source_key, cfg),
                    "freshness_status": "missing",
                    "freshness_lag_hours": None,
                    "last_run_at": None,
                    "last_success_at": None,
                    "last_failure_at": None,
                    "last_row_count": None,
                    "previous_row_count": None,
                    "row_delta": None,
                    "issue_count": 0,
                    "details": {
                        "message": "No ingestion run recorded yet for this configured source.",
                    },
                }
            )

        for row in rows:
            if row.source_key in DATASETS:
                continue
            sources.append(self._serialize(row))

        sources.sort(key=lambda item: str(item.get("source_key", "")))
        summary = {
            "total_sources": len(sources),
            "fresh": sum(1 for item in sources if item.get("freshness_status") == "fresh"),
            "stale": sum(1 for item in sources if item.get("freshness_status") == "stale"),
            "critical": sum(1 for item in sources if item.get("freshness_status") == "critical"),
            "missing": sum(1 for item in sources if item.get("freshness_status") == "missing"),
            "failed_last_run": sum(1 for item in sources if item.get("status") == "failed"),
            "by_adaptive_role": summarize_dataset_roles(require_enabled=False),
            "gating_sources": sum(1 for item in sources if bool(item.get("used_for_adaptive_gating"))),
        }
        return {
            "summary": summary,
            "sources": sources,
            "generated_at": self._utcnow().isoformat(),
        }

    @staticmethod
    def _to_int(value: Any) -> Optional[int]:
        try:
            if value is None:
                return None
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    @classmethod
    def _expected_refresh_hours(cls, source_key: str, config: Dict[str, Any]) -> int:
        if source_key in cls._EXPECTED_REFRESH_HOURS:
            return cls._EXPECTED_REFRESH_HOURS[source_key]

        schedule = str(config.get("sync_schedule", "")).lower()
        frequency = str(config.get("frequency", "")).lower()
        token = schedule or frequency
        if token == "daily":
            return 24
        if token == "weekly":
            return 24 * 7
        if token == "monthly":
            return 24 * 30
        if token == "yearly":
            return 24 * 365
        return 24

    @staticmethod
    def _normalize_datetime(value: Optional[datetime]) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def _freshness(
        cls,
        *,
        last_success_at: Optional[datetime],
        expected_refresh_hours: int,
        now: datetime,
    ) -> Tuple[Optional[float], str]:
        last_success = cls._normalize_datetime(last_success_at)
        if not last_success:
            return None, "missing"

        lag_hours = max(0.0, (now - last_success).total_seconds() / 3600.0)
        if lag_hours <= expected_refresh_hours * 1.25:
            return round(lag_hours, 2), "fresh"
        if lag_hours <= expected_refresh_hours * 2.0:
            return round(lag_hours, 2), "stale"
        return round(lag_hours, 2), "critical"

    @staticmethod
    def _build_details(result: Dict[str, Any], issue_count: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for key in (
            "target",
            "message",
            "error",
            "valid",
            "timestamp",
            "source_attachment_url",
            "source_attachment_label",
            "parent_source",
            "profile_id",
            "dataset",
            "edition",
            "version",
            "profile_count",
            "profile_rows",
        ):
            if key in result:
                payload[key] = result.get(key)
        payload["issue_count"] = issue_count
        if isinstance(result.get("issues"), list):
            payload["issues"] = result.get("issues")
        return payload

    @staticmethod
    def _serialize(row: models.DataSourceHealth) -> Dict[str, Any]:
        adaptive_role = get_dataset_adaptive_role(row.source_key)
        return {
            "source_key": row.source_key,
            "source_name": row.source_name,
            "adaptive_role": adaptive_role,
            "live_update_mode": get_dataset_live_update_mode(row.source_key),
            "scientific_use": get_dataset_scientific_use(row.source_key),
            "used_for_adaptive_gating": supports_adaptive_readiness_gate(row.source_key),
            "status": row.status,
            "schema_version": row.schema_version,
            "expected_refresh_hours": row.expected_refresh_hours,
            "freshness_status": row.freshness_status,
            "freshness_lag_hours": row.freshness_lag_hours,
            "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
            "last_success_at": row.last_success_at.isoformat() if row.last_success_at else None,
            "last_failure_at": row.last_failure_at.isoformat() if row.last_failure_at else None,
            "last_row_count": row.last_row_count,
            "previous_row_count": row.previous_row_count,
            "row_delta": row.row_delta,
            "issue_count": row.issue_count,
            "details": row.details if isinstance(row.details, dict) else {},
        }
