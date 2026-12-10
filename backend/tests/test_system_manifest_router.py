from fastapi.testclient import TestClient

from main import app


def test_system_manifest_describes_ce_c3t_v3_runtime():
    with TestClient(app) as client:
        res_v3 = client.get("/api/v3/system/manifest")
        res_v2_alias = client.get("/api/v2/system/manifest")

    assert res_v3.status_code == 200, res_v3.text
    assert res_v2_alias.status_code == 200, res_v2_alias.text
    payload = res_v3.json()

    assert payload["product"]["version"] == "3.5.0"
    assert payload["product"]["build_focus"] == "ce_c3t_v3_scientific_cockpit"
    assert payload["runtime"]["api_prefix"] == "/api/v3"
    assert payload["runtime"]["backend_default_port"] == 8010
    assert payload["adaptive_ai"]["retraining_execution"]["execution_available"] is True
    assert payload["adaptive_ai"]["retraining_execution"]["gate_endpoint"] == "/api/v3/governance/ope-gate"

    router_keys = {item["key"] for item in payload["active_routers"]}
    assert {"twin_sync", "simulation", "causal_learning", "control_mobo", "governance", "system"}.issubset(
        router_keys
    )
    assert payload["data_surface"]["role_counts"]["operational_signal"] >= 1


def test_root_endpoint_links_to_v3_system_manifest():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["api_prefix"] == "/api/v3"
    assert payload["system_manifest"] == "/api/v3/system/manifest"
    assert payload["access_mode"] == "open_access_research"
