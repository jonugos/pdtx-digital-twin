import asyncio

import pandas as pd
import scripts.data_connectors.nhs_wlmds_connector as nhs_wlmds_connector
import scripts.data_connectors.synthea_runner as synthea_runner
from services.etl import data_ingester as data_ingester_module


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeBinaryResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_ingest_sources_marks_gbd_as_skipped_when_export_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "gbd": {
                "enabled": True,
                "target": str(tmp_path / "gbd_burden.parquet"),
            }
        },
    )
    monkeypatch.delenv("GBD_EXPORT_URL", raising=False)
    monkeypatch.setattr(
        data_ingester_module.DataIngester,
        "_persist_source_reliability",
        lambda *args, **kwargs: None,
    )

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    results = asyncio.run(ingester.ingest_sources(["gbd"]))

    assert "gbd" in results
    assert results["gbd"]["status"] == "skipped_config"
    assert "GBD_EXPORT_URL" in str(results["gbd"]["message"])


def test_fetch_synthea_falls_back_to_seed_dataset_when_runtime_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "synthea": {
                "enabled": True,
                "output": str(tmp_path / "synthea_patients.csv"),
                "patient_count": 10,
            }
        },
    )

    def _raise_runtime_error():
        raise RuntimeError("synthea runtime unavailable")

    monkeypatch.setattr(synthea_runner, "ensure_repo", _raise_runtime_error)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_synthea())

    assert dataframe is not None
    assert len(dataframe) > 0
    assert {"patient_id", "birthdate", "gender", "primary_condition"}.issubset(set(dataframe.columns))


def test_fetch_synthea_uses_fallback_when_runtime_path_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "synthea": {
                "enabled": True,
                "path": str(tmp_path / "synthea_runtime_missing"),
                "output": str(tmp_path / "synthea_patients.csv"),
                "patient_count": 10,
            }
        },
    )

    def _should_not_run():
        raise RuntimeError("ensure_repo should not run when runtime path is missing")

    monkeypatch.setattr(synthea_runner, "ensure_repo", _should_not_run)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_synthea())

    assert dataframe is not None
    assert len(dataframe) > 0
    assert {"patient_id", "birthdate", "gender", "primary_condition"}.issubset(set(dataframe.columns))


def test_fetch_world_bank_returns_normalized_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "world_bank_health_expenditure": {
                "enabled": True,
                "url": "https://api.worldbank.org/v2",
                "countries": ["GBR"],
                "indicators": ["SH.XPD.CHEX.GD.ZS"],
                "target": str(tmp_path / "world_bank_health_indicators.parquet"),
            }
        },
    )

    payload = [
        {"page": 1, "pages": 1, "per_page": "200", "total": 2},
        [
            {
                "country": {"id": "GBR", "value": "United Kingdom"},
                "indicator": {"id": "SH.XPD.CHEX.GD.ZS", "value": "Current health expenditure (% of GDP)"},
                "date": "2023",
                "value": 10.4,
                "decimal": 1,
            },
            {
                "country": {"id": "GBR", "value": "United Kingdom"},
                "indicator": {"id": "SH.XPD.CHEX.GD.ZS", "value": "Current health expenditure (% of GDP)"},
                "date": "2022",
                "value": 10.1,
                "decimal": 1,
            },
        ],
    ]

    def fake_get(url, params=None, timeout=None):  # noqa: ARG001
        assert "/country/GBR/indicator/SH.XPD.CHEX.GD.ZS" in url
        return _FakeResponse(payload)

    monkeypatch.setattr(data_ingester_module.requests, "get", fake_get)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_world_bank())

    assert dataframe is not None
    assert len(dataframe) == 2
    assert set(["country", "indicator", "year", "value"]).issubset(set(dataframe.columns))
    assert dataframe["country"].iloc[0] == "GBR"


def test_fetch_ons_dataset_returns_normalized_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "ons_dataset_api": {
                "enabled": True,
                "url": "https://api.beta.ons.gov.uk/v1",
                "dataset_id": "wellbeing-quarterly",
                "edition": "time-series",
                "wildcard_dim": "time",
                "fixed_dimensions": {
                    "geography": "K02000001",
                    "estimate": "average-mean",
                    "measureofwellbeing": "anxiety",
                    "seasonaladjustment": "non-seasonal-adjustment",
                },
                "target": str(tmp_path / "ons_operational_context.parquet"),
            }
        },
    )

    def fake_get(url, params=None, timeout=None):  # noqa: ARG001
        if url.endswith("/datasets/wellbeing-quarterly/editions/time-series"):
            return _FakeResponse(
                {
                    "links": {
                        "latest_version": {
                            "id": "9",
                            "href": "https://api.beta.ons.gov.uk/v1/datasets/wellbeing-quarterly/editions/time-series/versions/9",
                        }
                    }
                }
            )
        if url.endswith("/datasets/wellbeing-quarterly/editions/time-series/versions/9"):
            return _FakeResponse(
                {
                    "dimensions": [
                        {"name": "time"},
                        {"name": "geography"},
                        {"name": "estimate"},
                        {"name": "measureofwellbeing"},
                        {"name": "seasonaladjustment"},
                    ]
                }
            )
        if url.endswith("/datasets/wellbeing-quarterly/editions/time-series/versions/9/observations"):
            assert params is not None
            assert params.get("time") == "*"
            assert params.get("geography") == "K02000001"
            return _FakeResponse(
                {
                    "dimensions": {
                        "geography": {"option": {"id": "K02000001", "label": "United Kingdom"}},
                        "measureofwellbeing": {"option": {"id": "anxiety", "label": "Anxiety"}},
                    },
                    "unit_of_measure": {"id": "score", "label": "Score"},
                    "observations": [
                        {
                            "dimensions": {
                                "Time": {"id": "2023-q4", "label": "2023 Q4"},
                            },
                            "observation": "3.10",
                        },
                        {
                            "dimensions": {
                                "Time": {"id": "2022-q4", "label": "2022 Q4"},
                            },
                            "observation": "3.00",
                        },
                    ],
                }
            )
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(data_ingester_module.requests, "get", fake_get)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_ons_dataset())

    assert dataframe is not None
    assert len(dataframe) == 2
    assert set(["country", "indicator", "year", "value"]).issubset(set(dataframe.columns))
    assert dataframe["country"].iloc[0] == "K02000001"
    assert dataframe["year"].max() == 2023


def test_fetch_ons_dataset_supports_multiple_profiles(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "ons_dataset_api": {
                "enabled": True,
                "url": "https://api.beta.ons.gov.uk/v1",
                "profiles": [
                    {
                        "profile_id": "p1",
                        "dataset_id": "wellbeing-quarterly",
                        "edition": "time-series",
                        "version": "9",
                        "wildcard_dim": "time",
                        "fixed_dimensions": {
                            "geography": "K02000001",
                            "estimate": "average-mean",
                            "measureofwellbeing": "anxiety",
                            "seasonaladjustment": "non-seasonal-adjustment",
                        },
                        "mapping": {
                            "country_dimension": "geography",
                            "period_dimension": "time",
                            "indicator_prefix": "wellbeing-quarterly",
                            "indicator_dimensions": ["measureofwellbeing"],
                        },
                    },
                    {
                        "profile_id": "p2",
                        "dataset_id": "weekly-deaths-region",
                        "edition": "time-series",
                        "version": "104",
                        "wildcard_dim": "time",
                        "fixed_dimensions": {
                            "geography": "E92000001",
                            "week": "week-52",
                            "causeofdeath": "all-causes",
                        },
                        "mapping": {
                            "country_dimension": "geography",
                            "period_dimension": "time",
                            "indicator_prefix": "weekly-deaths-region",
                            "indicator_dimensions": ["causeofdeath"],
                        },
                    },
                ],
                "target": str(tmp_path / "ons_operational_context.parquet"),
            }
        },
    )

    def fake_get(url, params=None, timeout=None):  # noqa: ARG001
        if url.endswith("/datasets/wellbeing-quarterly/editions/time-series/versions/9"):
            return _FakeResponse(
                {
                    "dimensions": [
                        {"name": "time"},
                        {"name": "geography"},
                        {"name": "estimate"},
                        {"name": "measureofwellbeing"},
                        {"name": "seasonaladjustment"},
                    ]
                }
            )
        if url.endswith("/datasets/wellbeing-quarterly/editions/time-series/versions/9/observations"):
            return _FakeResponse(
                {
                    "dimensions": {
                        "geography": {"option": {"id": "K02000001", "label": "United Kingdom"}},
                        "measureofwellbeing": {"option": {"id": "anxiety", "label": "Anxiety"}},
                    },
                    "observations": [
                        {
                            "dimensions": {"Time": {"id": "2023-q4", "label": "2023 Q4"}},
                            "observation": "3.10",
                        }
                    ],
                }
            )
        if url.endswith("/datasets/weekly-deaths-region/editions/time-series/versions/104"):
            return _FakeResponse(
                {
                    "dimensions": [
                        {"name": "time"},
                        {"name": "geography"},
                        {"name": "week"},
                        {"name": "causeofdeath"},
                    ]
                }
            )
        if url.endswith("/datasets/weekly-deaths-region/editions/time-series/versions/104/observations"):
            return _FakeResponse(
                {
                    "dimensions": {
                        "geography": {"option": {"id": "E92000001", "label": "England"}},
                        "causeofdeath": {"option": {"id": "all-causes", "label": "All causes"}},
                    },
                    "observations": [
                        {
                            "dimensions": {"Time": {"id": "2024", "label": "2024"}},
                            "observation": "15000",
                        }
                    ],
                }
            )
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(data_ingester_module.requests, "get", fake_get)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_ons_dataset())

    assert dataframe is not None
    assert len(dataframe) == 2
    assert set(["country", "indicator", "year", "value", "profile_id"]).issubset(set(dataframe.columns))
    assert set(dataframe["profile_id"].tolist()) == {"p1", "p2"}


def test_ingest_dataset_ons_exposes_profile_row_telemetry(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "ons_dataset_api": {
                "enabled": True,
                "target": str(tmp_path / "ons_operational_context.parquet"),
            }
        },
    )

    async def fake_fetch_dataset(self, name):  # noqa: ARG001
        return pd.DataFrame(
            [
                {
                    "country": "K02000001",
                    "indicator": "wellbeing-quarterly.anxiety",
                    "year": 2023,
                    "value": 3.1,
                    "dataset": "wellbeing-quarterly",
                    "edition": "time-series",
                    "version": "9",
                    "profile_id": "p1",
                },
                {
                    "country": "K02000001",
                    "indicator": "wellbeing-quarterly.anxiety",
                    "year": 2022,
                    "value": 3.0,
                    "dataset": "wellbeing-quarterly",
                    "edition": "time-series",
                    "version": "9",
                    "profile_id": "p1",
                },
                {
                    "country": "E92000001",
                    "indicator": "weekly-deaths-region.all-causes",
                    "year": 2024,
                    "value": 15000,
                    "dataset": "weekly-deaths-region",
                    "edition": "time-series",
                    "version": "104",
                    "profile_id": "p2",
                },
            ]
        )

    monkeypatch.setattr(data_ingester_module.DataIngester, "_fetch_dataset", fake_fetch_dataset)
    monkeypatch.setattr(data_ingester_module, "validate_dataset", lambda *args, **kwargs: (True, []))
    monkeypatch.setattr(data_ingester_module, "load_to_parquet", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        data_ingester_module.DataIngester,
        "_sync_dataset_to_operational_db",
        lambda *args, **kwargs: {"status": "loaded"},
    )

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    result = asyncio.run(ingester._ingest_dataset("ons_dataset_api"))

    assert result["status"] == "success"
    assert result["profile_count"] == 2
    assert result["profile_rows"] == {"p1": 2, "p2": 1}
    assert result["profile_metadata"]["p1"]["dataset"] == "wellbeing-quarterly"
    assert result["profile_metadata"]["p2"]["dataset"] == "weekly-deaths-region"


def test_fetch_nhs_wlmds_returns_indicator_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "nhs_wlmds": {
                "enabled": True,
                "url": "https://www.england.nhs.uk/fake/wlmds.csv",
                "country_code": "GBR",
                "indicator_prefix": "nhs_wlmds",
                "target": str(tmp_path / "nhs_wlmds_indicators.parquet"),
            }
        },
    )

    csv_payload = (
        "Week Ending Date,Metric,Category,Waiting Bands,Count\n"
        "19/09/2021,Age,0-18 Years,01 To 18 Weeks,389905\n"
        "19/09/2021,Age,0-18 Years,18 To 52 Weeks,161425\n"
    )

    def fake_get(url, timeout=None):  # noqa: ARG001
        return _FakeBinaryResponse(csv_payload.encode("utf-8"), status_code=200)

    monkeypatch.setattr(nhs_wlmds_connector.requests, "get", fake_get)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_nhs_wlmds())

    assert dataframe is not None
    assert len(dataframe) == 2
    assert set(["country", "indicator", "year", "value"]).issubset(set(dataframe.columns))
    assert set(dataframe["country"]) == {"GBR"}
    assert set(dataframe["year"]) == {2021}


def test_fetch_bpi_challenge_returns_event_rows_from_local_file(monkeypatch, tmp_path):
    bpi_path = tmp_path / "mini_bpi.xes"
    bpi_path.write_text(
        (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<log>"
            "<trace>"
            '<string key="concept:name" value="case_001"/>'
            "<event>"
            '<string key="concept:name" value="Start"/>'
            '<date key="time:timestamp" value="2024-01-01T09:00:00.000Z"/>'
            "</event>"
            "<event>"
            '<string key="concept:name" value="Review"/>'
            '<date key="time:timestamp" value="2024-01-01T11:00:00.000Z"/>'
            "</event>"
            "</trace>"
            "</log>"
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        data_ingester_module,
        "DATASETS",
        {
            "bpi_challenge": {
                "enabled": True,
                "path": str(bpi_path),
                "source_label": "bpi_test",
                "max_traces": 50,
                "max_events": 500,
                "target": str(tmp_path / "bpi_events.parquet"),
            }
        },
    )

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    dataframe = asyncio.run(ingester._fetch_bpi_challenge())

    assert dataframe is not None
    assert len(dataframe) == 2
    assert set(["case_key", "event_name", "event_timestamp", "event_index"]).issubset(set(dataframe.columns))
    assert dataframe["source"].iloc[0] == "bpi_test"
