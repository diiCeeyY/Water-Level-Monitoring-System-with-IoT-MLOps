"""Unit and integration tests for FastAPI inference endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from wlm.serving.app import app
from wlm.serving.deps import get_settings


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_ready_endpoint(client: TestClient):
    resp = client.get("/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["models_loaded"] is True


def test_models_endpoint(client: TestClient):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    model_names = [m["model"] for m in data["models"]]
    assert "wlm-forecast-6h" in model_names
    assert "wlm-forecast-24h" in model_names
    assert "wlm-anomaly-iforest" in model_names


def test_forecast_endpoint(client: TestClient):
    payload = {"device_id": "tank-01"}
    resp = client.post("/v1/forecast", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["device_id"] == "tank-01"
    assert "level_now_pct" in data
    assert "forecasts" in data
    assert len(data["forecasts"]) == 2

    # Check 6h and 24h horizons
    horizons = [f["horizon_h"] for f in data["forecasts"]]
    assert 6 in horizons
    assert 24 in horizons

    # Check autonomy
    assert "autonomy" in data
    assert "rate_h" in data["autonomy"]
    assert "profile_h" in data["autonomy"]

    # Check data quality
    assert "data_quality" in data
    assert "valid_frac_1h" in data["data_quality"]


def test_anomaly_endpoint(client: TestClient):
    payload = {"device_id": "tank-01"}
    resp = client.post("/v1/anomaly", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["device_id"] == "tank-01"
    assert "anomaly_score" in data
    assert "threshold" in data
    assert "is_anomaly" in data
    assert "diagnosis" in data
    assert "features" in data


def test_admin_reload_endpoint(client: TestClient):
    settings = get_settings()

    # Unauthorized without header
    unauth_resp = client.post("/admin/reload")
    assert unauth_resp.status_code == 401

    # Unauthorized with wrong header
    wrong_resp = client.post("/admin/reload", headers={"X-Admin-Token": "bad-token"})
    assert wrong_resp.status_code == 401

    # Authorized with valid header
    ok_resp = client.post("/admin/reload", headers={"X-Admin-Token": settings.admin_token})
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["status"] == "reloaded"
    assert len(data["reloaded"]) == 3
