from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.config import Base
from database import models
from services.etl.config import DATASETS
from services.etl.source_reliability import SourceReliabilityService


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_source_reliability_upsert_tracks_row_delta_and_failures(db_session):
    service = SourceReliabilityService(db_session)

    service.update_from_etl_result(
        source_key="socrata",
        result={
            "status": "success",
            "rows": 120,
            "issues": [],
            "message": "Loaded",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        dataset_config={"name": "Socrata", "url": "https://data.cms.gov", "sync_schedule": "daily"},
    )

    row = db_session.query(models.DataSourceHealth).filter_by(source_key="socrata").first()
    assert row is not None
    assert row.last_row_count == 120
    assert row.previous_row_count is None
    assert row.row_delta is None
    assert row.status == "success"

    service.update_from_etl_result(
        source_key="socrata",
        result={
            "status": "failed",
            "rows": 95,
            "issues": ["timeout"],
            "error": "timeout",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        dataset_config={"name": "Socrata", "url": "https://data.cms.gov", "sync_schedule": "daily"},
    )

    row = db_session.query(models.DataSourceHealth).filter_by(source_key="socrata").first()
    assert row.status == "failed"
    assert row.last_row_count == 95
    assert row.previous_row_count == 120
    assert row.row_delta == -25
    assert row.issue_count == 1
    assert row.last_failure_at is not None


def test_source_reliability_snapshot_reports_freshness_summary(db_session):
    service = SourceReliabilityService(db_session)

    service.update_from_etl_result(
        source_key="who_gho",
        result={"status": "success", "rows": 10, "issues": []},
        dataset_config={"name": "WHO", "frequency": "weekly"},
    )
    service.update_from_etl_result(
        source_key="gbd",
        result={"status": "success", "rows": 20, "issues": []},
        dataset_config={"name": "GBD", "frequency": "monthly"},
    )

    # Force one stale/critical source to exercise summary counts.
    row = db_session.query(models.DataSourceHealth).filter_by(source_key="who_gho").first()
    row.last_success_at = datetime.now(timezone.utc) - timedelta(hours=24 * 20)
    row.expected_refresh_hours = 24
    db_session.commit()

    snapshot = service.get_health_snapshot()
    assert snapshot["summary"]["total_sources"] >= len(DATASETS)
    assert snapshot["summary"]["critical"] >= 1
    assert "operational_signal" in snapshot["summary"]["by_adaptive_role"]
    assert snapshot["summary"]["gating_sources"] >= 1
    assert len(snapshot["sources"]) >= len(DATASETS)
    first = snapshot["sources"][0]
    assert "adaptive_role" in first
    assert "scientific_use" in first
