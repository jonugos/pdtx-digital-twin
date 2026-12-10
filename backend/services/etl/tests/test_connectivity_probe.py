import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.services.etl.config import DATASETS
from backend.services.etl.connectivity_probe import probe_connector
from backend.services.etl.source_reliability import SourceReliabilityService
from database.config import Base


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = testing_session_local()
    try:
        yield session
    finally:
        session.close()


class _FakeResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload

    def iter_lines(self, decode_unicode=True):  # noqa: ARG002
        if isinstance(self._payload, str):
            for line in self._payload.splitlines():
                yield line
            return
        yield ""

    def close(self):
        return None


def test_probe_socrata_success(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert "resource/demo-id.json" in url
        return _FakeResponse([{"id": "1"}], status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "socrata",
        {
            "enabled": True,
            "url": "https://data.cdc.gov",
            "dataset_id": "demo-id",
        },
    )
    assert result["status"] == "ok"
    assert result["sample_rows"] == 1


def test_probe_eurostat_success(monkeypatch):
    payload = {
        "id": ["geo", "time"],
        "size": [1, 1],
        "dimension": {
            "geo": {"category": {"index": {"DE": 0}}},
            "time": {"category": {"index": {"2022": 0}}},
        },
        "value": {"0": 1.23},
    }

    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert "hlth_silc_05" in url
        return _FakeResponse(payload, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "eurostat",
        {
            "enabled": True,
            "url": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data",
            "codes": ["hlth_silc_05"],
            "countries": ["DE"],
        },
    )
    assert result["status"] == "ok"
    assert result["dataset_code"] == "hlth_silc_05"


def test_probe_who_gho_success(monkeypatch):
    payload = {
        "value": [{"IndicatorCode": "MDDEP_C", "SpatialDim": "DEU"}],
    }

    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert "/MDDEP_C" in url
        return _FakeResponse(payload, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "who_gho",
        {
            "enabled": True,
            "indicators": ["mddep_c"],
        },
    )
    assert result["status"] == "ok"
    assert result["indicator"] == "MDDEP_C"


def test_probe_world_bank_success(monkeypatch):
    payload = [
        {"page": 1, "pages": 1, "per_page": "1", "total": 1},
        [
            {
                "indicator": {"id": "SH.XPD.CHEX.GD.ZS", "value": "Current health expenditure (% of GDP)"},
                "country": {"id": "GBR", "value": "United Kingdom"},
                "date": "2023",
                "value": 10.5,
            }
        ],
    ]

    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert "/country/GBR/indicator/SH.XPD.CHEX.GD.ZS" in url
        return _FakeResponse(payload, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "world_bank_health_expenditure",
        {
            "enabled": True,
            "url": "https://api.worldbank.org/v2",
            "countries": ["GBR"],
            "indicators": ["SH.XPD.CHEX.GD.ZS"],
        },
    )
    assert result["status"] == "ok"
    assert result["country"] == "GBR"
    assert result["indicator"] == "SH.XPD.CHEX.GD.ZS"


def test_probe_ons_dataset_success(monkeypatch):
    payload = {
        "id": "wellbeing-quarterly",
        "edition": "time-series",
        "links": {
            "latest_version": {
                "id": "9",
                "href": "https://api.beta.ons.gov.uk/v1/datasets/wellbeing-quarterly/editions/time-series/versions/9",
            }
        },
    }

    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert "/datasets/wellbeing-quarterly/editions/time-series" in url
        return _FakeResponse(payload, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "ons_dataset_api",
        {
            "enabled": True,
            "url": "https://api.beta.ons.gov.uk/v1",
            "dataset_id": "wellbeing-quarterly",
            "edition": "time-series",
        },
    )

    assert result["status"] == "ok"
    assert result["dataset_id"] == "wellbeing-quarterly"
    assert result["latest_version"] == "9"


def test_probe_ons_dataset_with_profiles_uses_first_profile(monkeypatch):
    payload = {
        "id": "weekly-deaths-region",
        "edition": "time-series",
        "links": {
            "latest_version": {
                "id": "104",
                "href": "https://api.beta.ons.gov.uk/v1/datasets/weekly-deaths-region/editions/time-series/versions/104",
            }
        },
    }

    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert "/datasets/weekly-deaths-region/editions/time-series" in url
        return _FakeResponse(payload, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "ons_dataset_api",
        {
            "enabled": True,
            "url": "https://api.beta.ons.gov.uk/v1",
            "profiles": [
                {
                    "dataset_id": "weekly-deaths-region",
                    "edition": "time-series",
                },
                {
                    "dataset_id": "weekly-deaths-health-board",
                    "edition": "time-series",
                },
            ],
        },
    )

    assert result["status"] == "ok"
    assert result["dataset_id"] == "weekly-deaths-region"
    assert result["profile_count"] == 2
    assert result["profiles"] == [
        "weekly-deaths-region:time-series",
        "weekly-deaths-health-board:time-series",
    ]


def test_probe_fhir_sandbox_success(monkeypatch):
    payload = {
        "resourceType": "CapabilityStatement",
        "fhirVersion": "4.0.1",
    }

    def fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        assert url.endswith("/metadata")
        return _FakeResponse(payload, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "fhir_sandbox",
        {
            "enabled": True,
            "url": "https://hapi.fhir.org/baseR4",
        },
    )
    assert result["status"] == "ok"
    assert result["fhir_version"] == "4.0.1"


def test_probe_disabled_connector():
    result = probe_connector("synthea", {"enabled": False})
    assert result["status"] == "disabled"


def test_probe_gbd_without_export_url_uses_portal_probe(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None, allow_redirects=True):  # noqa: ARG001
        assert "vizhub.healthdata.org" in url
        return _FakeResponse({}, status_code=200)

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "gbd",
        {
            "enabled": True,
            "url": "https://vizhub.healthdata.org/gbd-compare",
        },
    )
    assert result["status"] == "ok"
    assert result["ingestion_ready"] is False


def test_probe_synthea_uses_bundled_seed_when_runtime_missing(tmp_path):
    missing_runtime_path = tmp_path / "synthea-runtime-not-here"
    result = probe_connector(
        "synthea",
        {
            "enabled": True,
            "path": str(missing_runtime_path),
        },
    )
    assert result["status"] == "ok"
    endpoint = str(result.get("endpoint", ""))
    fallback_seed = str(result.get("fallback_seed", ""))
    assert (
        endpoint.endswith("synthetic_cohort.csv")
        or endpoint == "embedded://synthea_fallback_seed"
    )
    assert (
        fallback_seed.endswith("synthetic_cohort.csv")
        or fallback_seed == "embedded://synthea_fallback_seed"
    )


def test_probe_nhs_wlmds_success(monkeypatch):
    header_line = "Week Ending Date,Metric,Category,Waiting Bands,Count"

    def fake_get(url, stream=True, timeout=None):  # noqa: ARG001
        assert "WLMDS" in url
        return _FakeResponse(header_line, status_code=200, headers={"Content-Type": "text/csv"})

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "nhs_wlmds",
        {
            "enabled": True,
            "url": "https://example.org/WLMDS.csv",
        },
    )
    assert result["status"] == "ok"
    assert result["has_csv_header"] is True


def test_probe_bpi_challenge_success_with_remote_url(monkeypatch):
    def fake_get(url, stream=True, timeout=None, allow_redirects=True):  # noqa: ARG001
        assert "data.4tu.nl" in url
        return _FakeResponse(
            payload={},
            status_code=200,
            headers={"Content-Type": "application/xml", "Content-Length": "2048"},
        )

    monkeypatch.setattr("backend.services.etl.connectivity_probe.requests.get", fake_get)
    result = probe_connector(
        "bpi_challenge",
        {
            "enabled": True,
            "url": "https://data.4tu.nl/file/demo",
        },
    )
    assert result["status"] == "ok"
    assert result["source_mode"] == "remote_url"
    assert result["content_length_bytes"] == 2048


def test_source_reliability_includes_configured_sources_when_empty(db_session):
    service = SourceReliabilityService(db_session)
    snapshot = service.get_health_snapshot()

    assert snapshot["summary"]["total_sources"] >= len(DATASETS)
    source_keys = {row["source_key"] for row in snapshot["sources"]}
    assert set(DATASETS.keys()).issubset(source_keys)
    assert all("status" in row for row in snapshot["sources"])
