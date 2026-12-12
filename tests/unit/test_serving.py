"""Unit tests for FastAPI inference endpoints with isolated model and telemetry fixtures."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from wlm.features.anomaly import ANOMALY_FEATURE_COLS, build_anomaly_features
from wlm.features.forecasting import build_forecasting_features, fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.anomaly import AnomalyDetector
from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.serving.deps import Settings
from wlm.serving.registry import LoadedModelContainer, ModelRegistryService


class _ConstantModel:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), 60.0)


class _TestRegistry:
    def __init__(self, container: LoadedModelContainer):
        self.container = container

    @property
    def is_loaded(self) -> bool:
        return True

    def get_container(self) -> LoadedModelContainer:
        return self.container

    def load_champion_models(self) -> LoadedModelContainer:
        return self.container


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    from wlm.serving import app as app_module
    from wlm.serving import deps, routes, service

    timestamps = pd.date_range("2026-07-01T00:00:00Z", periods=3 * 24 * 60, freq="min")
    levels = 70.0 - np.arange(len(timestamps)) * 0.0002
    raw = pd.DataFrame(
        {
            "device_id": "tank-01",
            "ts": timestamps,
            "distance_cm": 100.0 - levels,
            "level_pct": levels,
            "volume_l": levels * 11.78,
            "pump_on": False,
            "sensor_ok": True,
            "rssi": -70,
        }
    )
    grid = resample_to_grid(raw)
    profile = fit_consumption_profile(grid, train_end=grid["time"].iloc[-96])
    forecast_features = build_forecasting_features(grid, profile=profile)
    forecast_cols = [
        column
        for column in forecast_features.columns
        if column
        not in {
            "device_id",
            "time",
            "level",
            "volume_l",
            "pump_frac",
            "valid_frac",
            "valid_count",
            "message_count",
            "target_level_6h",
            "target_level_24h",
        }
    ]
    forecast_6h = ForecastBundle(
        model=_ConstantModel(),
        horizon="6h",
        feature_cols=forecast_cols,
        profile=profile,
        model_name="wlm-forecast-6h",
    )
    forecast_24h = ForecastBundle(
        model=_ConstantModel(),
        horizon="24h",
        feature_cols=forecast_cols,
        profile=profile,
        model_name="wlm-forecast-24h",
    )

    anomaly_features = build_anomaly_features(grid, raw=raw, profile=profile)
    detector = AnomalyDetector.create(list(ANOMALY_FEATURE_COLS), n_estimators=10)
    detector.fit(anomaly_features)
    detector.calibrate_threshold(anomaly_features)
    anomaly = AnomalyBundle(
        detector=detector,
        profile=profile,
        model_name="wlm-anomaly-iforest",
    )
    container = LoadedModelContainer(
        forecast_6h=forecast_6h,
        forecast_24h=forecast_24h,
        anomaly=anomaly,
        loaded_at=datetime.now(timezone.utc),
        source="test",
    )
    model_registry = _TestRegistry(container)
    settings = deps.Settings(API_ADMIN_TOKEN="test-token")
    telemetry = {"raw": raw}

    monkeypatch.setattr(app_module, "get_registry_service", lambda: model_registry)
    monkeypatch.setattr(routes, "get_registry_service", lambda: model_registry)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "check_db_connection", lambda settings: True)
    monkeypatch.setattr(
        service,
        "fetch_recent_telemetry",
        lambda *args, **kwargs: telemetry["raw"],
    )

    with TestClient(app_module.app) as client:
        yield client, telemetry


def test_health_endpoint(api):
    client, _ = api
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_endpoint(api):
    client, _ = api
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_models_endpoint(api):
    client, _ = api
    response = client.get("/v1/models")
    assert response.status_code == 200
    model_names = [model["model"] for model in response.json()["models"]]
    assert model_names == [
        "wlm-forecast-6h",
        "wlm-forecast-24h",
        "wlm-anomaly-iforest",
    ]


def test_forecast_endpoint(api):
    client, _ = api
    response = client.post("/v1/forecast", json={"device_id": "tank-01"})
    assert response.status_code == 200
    data = response.json()
    assert data["device_id"] == "tank-01"
    assert [item["horizon_h"] for item in data["forecasts"]] == [6, 24]
    assert "autonomy" in data
    assert "data_quality" in data


def test_anomaly_endpoint(api):
    client, _ = api
    response = client.post("/v1/anomaly", json={"device_id": "tank-01"})
    assert response.status_code == 200
    data = response.json()
    assert data["device_id"] == "tank-01"
    assert {"anomaly_score", "threshold", "is_anomaly", "diagnosis", "features"} <= data.keys()


def test_inference_rejects_insufficient_telemetry(api):
    client, telemetry = api
    telemetry["raw"] = telemetry["raw"].head(10)
    response = client.post("/v1/forecast", json={"device_id": "tank-01"})
    assert response.status_code == 409


def test_inference_rejects_invalid_request(api):
    client, _ = api
    response = client.post("/v1/forecast", json={"device_id": ""})
    assert response.status_code == 422


def test_admin_reload_requires_token_and_reloads(api):
    client, _ = api
    assert client.post("/admin/reload").status_code == 401
    assert client.post("/admin/reload", headers={"X-Admin-Token": "bad-token"}).status_code == 401

    response = client.post("/admin/reload", headers={"X-Admin-Token": "test-token"})
    assert response.status_code == 200
    assert len(response.json()["reloaded"]) == 3


def test_admin_reload_rejects_placeholder_token(api):
    from wlm.serving import app as app_module
    from wlm.serving import deps

    client, _ = api
    app_module.app.dependency_overrides[deps.get_settings] = lambda: Settings(
        API_ADMIN_TOKEN="CHANGEME"
    )
    try:
        response = client.post("/admin/reload", headers={"X-Admin-Token": "CHANGEME"})
    finally:
        app_module.app.dependency_overrides.pop(deps.get_settings, None)

    assert response.status_code == 401


def test_registry_fails_closed_when_no_champions_or_cache_exist(tmp_path):
    settings = Settings(
        MLFLOW_TRACKING_URI="http://127.0.0.1:1",
        MODEL_CACHE_DIR=str(tmp_path / "empty-cache"),
    )
    registry = ModelRegistryService(settings)
    with pytest.raises(FileNotFoundError, match="No champion or approved local-cache bundle"):
        registry.load_champion_models()


def test_blockage_uses_recent_raw_readings_in_api(api):
    client, telemetry = api
    raw = telemetry["raw"]
    recent = raw.index[-30:]
    raw.loc[recent, "distance_cm"] = [4.0, 4.1] * 15
    raw.loc[recent, "level_pct"] = 100.0
    raw.loc[recent, "volume_l"] = 1178.0
    response = client.post("/v1/anomaly", json={"device_id": "tank-01"})
    assert response.status_code == 200
    assert response.json()["diagnosis"] == "sensor_blocked"
    assert response.json()["features"]["dist_std_1h"] > 0.1
