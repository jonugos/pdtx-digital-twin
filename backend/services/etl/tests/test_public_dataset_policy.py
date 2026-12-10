from services.etl.config import get_public_dataset_keys, is_public_dataset


def test_is_public_dataset_classification_matches_open_data_policy():
    assert is_public_dataset("nhs_wlmds") is True
    assert is_public_dataset("bpi_challenge") is True
    assert is_public_dataset("socrata") is True
    assert is_public_dataset("fhir_sandbox") is False


def test_get_public_dataset_keys_can_exclude_synthetic_sources():
    keys = get_public_dataset_keys(include_synthetic=False, require_enabled=False)
    assert "synthea" not in keys
    assert "nhs_wlmds" in keys
    assert "bpi_challenge" in keys


def test_get_public_dataset_keys_runtime_ready_filter_excludes_unconfigured_gbd(monkeypatch):
    monkeypatch.delenv("GBD_EXPORT_URL", raising=False)
    keys = get_public_dataset_keys(
        include_synthetic=False,
        require_enabled=False,
        require_runtime_ready=True,
    )
    assert "gbd" not in keys
