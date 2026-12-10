import asyncio

import pandas as pd

from services.etl import data_ingester as data_ingester_module


def test_fetch_fhir_sandbox_returns_dataframe(monkeypatch):
    sample_rows = [
        {
            "resource_type": "Observation",
            "resource_id": "obs-1",
            "subject_id": "p-1",
            "code": "PHQ9",
            "display": "PHQ-9 total",
            "status": "final",
            "effective_datetime": "2026-02-09T10:00:00Z",
            "value_numeric": 14,
            "unit": "score",
        }
    ]

    import scripts.data_connectors.fhir_sandbox_connector as connector

    monkeypatch.setitem(
        data_ingester_module.DATASETS,
        "fhir_sandbox",
        {
            "url": "https://r4.smarthealthit.org",
            "resource_type": "Observation",
            "count": 10,
            "enabled": True,
            "target": "data/processed/fhir_observations.parquet",
        },
    )
    monkeypatch.setattr(connector, "fetch_fhir_bundle", lambda **kwargs: {"resourceType": "Bundle", "entry": []})
    monkeypatch.setattr(connector, "extract_outcome_rows", lambda bundle, resource_type: sample_rows)

    ingester = data_ingester_module.DataIngester()
    df = asyncio.run(ingester._fetch_fhir_sandbox())

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert list(df.columns) == list(sample_rows[0].keys())
    assert df.iloc[0]["resource_type"] == "Observation"


def test_ingest_all_includes_enabled_fhir_source(monkeypatch, tmp_path):
    target_path = tmp_path / "fhir_observations.parquet"
    fake_sources = {
        "fhir_sandbox": {
            "name": "FHIR Sandbox",
            "enabled": True,
            "target": str(target_path),
            "resource_type": "Observation",
            "count": 120,
        }
    }
    monkeypatch.setattr(data_ingester_module, "DATASETS", fake_sources)

    sample_df = pd.DataFrame(
        [
            {
                "resource_type": "Observation",
                "resource_id": f"obs-{idx}",
                "subject_id": f"p-{idx}",
                "code": "PHQ9",
                "display": "PHQ-9 total",
                "status": "final",
                "effective_datetime": "2026-02-09T10:00:00Z",
                "value_numeric": idx % 27,
                "unit": "score",
            }
            for idx in range(120)
        ]
    )

    async def fake_fetch_fhir(self):
        return sample_df

    captured = []

    def fake_persist(self, source, result):
        captured.append((source, result.get("status"), result.get("rows")))

    monkeypatch.setattr(data_ingester_module.DataIngester, "_fetch_fhir_sandbox", fake_fetch_fhir)
    monkeypatch.setattr(data_ingester_module.DataIngester, "_persist_source_reliability", fake_persist)

    ingester = data_ingester_module.DataIngester(base_path=str(tmp_path))
    results = asyncio.run(ingester.ingest_all())

    assert "fhir_sandbox" in results
    assert results["fhir_sandbox"]["status"] == "success"
    assert results["fhir_sandbox"]["rows"] == 120
    assert captured == [("fhir_sandbox", "success", 120)]
    assert target_path.exists()
