"""Unit tests for FastAPI inference endpoints with isolated model and telemetry fixtures."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock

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

    timestamps = pd.date_range("2026-07-01T00:00:00Z", periods=9 * 24 * 60 + 1, freq="min")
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


def test_model_loading_recovers_when_registry_starts_late(monkeypatch):
    from wlm.serving import app as app_module

    class DelayedRegistry:
        is_loaded = False
        attempts = 0

        def load_champion_models(self):
            self.attempts += 1
            if self.attempts == 1:
                raise ConnectionError("MLflow is starting")
            self.is_loaded = True

    registry = DelayedRegistry()
    sleep = AsyncMock()
    monkeypatch.setattr(app_module.asyncio, "sleep", sleep)
    asyncio.run(app_module._retry_model_load(registry))
    assert registry.is_loaded and registry.attempts == 2
    assert [call.args[0] for call in sleep.await_args_list] == [2.0, 4.0]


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


def test_historical_request_excludes_later_sensor_faults(api):
    client, telemetry = api
    raw = telemetry["raw"]
    cutoff = raw.ts.max()
    future = raw.tail(60).copy()
    future["ts"] += pd.Timedelta(hours=1)
    future["distance_cm"] = 42
    telemetry["raw"] = pd.concat([raw, future], ignore_index=True)
    response = client.post("/v1/forecast", json={"as_of": cutoff.isoformat()})
    assert response.status_code == 200
    assert pd.Timestamp(response.json()["as_of"]) == cutoff
    assert client.post("/v1/forecast", json={}).status_code == 409


def test_seven_days_cannot_replace_api_history(api):
    client, telemetry = api
    telemetry["raw"] = telemetry["raw"].tail(7 * 1440 + 1)
    assert client.post("/v1/forecast", json={}).status_code == 409


def test_warmup_can_warn_without_fabricating_forecast_pairs(api):
    client, telemetry = api
    raw = telemetry["raw"].tail(7 * 1440 + 1).copy()
    telemetry["raw"] = raw
    raw["pump_on"] = True
    raw.loc[raw.ts.dt.hour.eq(8), "level_pct"] = 14
    response = client.post("/v1/forecast", json={})
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "insufficient_history"
    assert detail["recurring_low"] is True
    assert "forecasts" not in detail
    raw.loc[raw.index[-60:], "sensor_ok"] = False
    assert not client.post("/v1/forecast", json={}).json()["detail"]["recurring_low"]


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


@pytest.mark.parametrize("fault", ["sensor_blocked", "sensor_frozen", "sensor_spike"])
def test_forecast_confidence_uses_same_sensor_diagnosis_as_anomaly(api, fault):
    client, telemetry = api
    raw = telemetry["raw"]
    recent = raw.index[-30:]
    if fault == "sensor_blocked":
        raw.loc[recent, "distance_cm"] = [4.0, 4.1] * 15
        raw.loc[recent, "level_pct"] = 100.0
        raw.loc[recent, "volume_l"] = 1178.0
    elif fault == "sensor_frozen":
        raw.loc[recent, "distance_cm"] = 30.0
    else:
        raw.loc[recent[-3], "distance_cm"] = 120.0
    payload = {"device_id": "tank-01"}
    anomaly = client.post("/v1/anomaly", json=payload)
    forecast = client.post("/v1/forecast", json=payload)
    assert anomaly.status_code == 200
    assert forecast.status_code == 409
    assert anomaly.json()["diagnosis"] == fault
    quality = forecast.json()["detail"]["data_quality"]
    assert quality["sensor_fault"] == fault
    assert quality["low_confidence"] is True


def test_explicit_as_of_excludes_future_rows_on_both_paths(api):
    client, telemetry = api
    raw = telemetry["raw"]
    cutoff = raw.ts.iloc[-61].floor("15min")
    payload = {"device_id": "tank-01", "as_of": cutoff.isoformat()}
    for endpoint in ["/v1/forecast", "/v1/anomaly"]:
        telemetry["raw"] = raw[raw.ts <= cutoff].copy()
        expected = client.post(endpoint, json=payload)
        telemetry["raw"] = raw.copy()
        telemetry["raw"].loc[raw.ts > cutoff, "distance_cm"] = 4.0
        actual = client.post(endpoint, json=payload)
        assert expected.status_code == actual.status_code == 200
        assert expected.json() == actual.json()


def test_valid_fraction_reports_a_full_hour_and_latest_bucket_still_gates(api):
    client, telemetry = api
    raw = telemetry["raw"].iloc[1:].copy()
    raw.loc[raw.index[-6:], "sensor_ok"] = False
    telemetry["raw"] = raw
    result = client.post("/v1/forecast", json={"device_id": "tank-01"})
    assert result.status_code == 200
    quality = result.json()["data_quality"]
    assert quality["valid_frac_1h"] == pytest.approx(0.9)
    assert quality["low_confidence"] is True


def test_forecast_sensor_confidence_controls_predicted_warning(api, monkeypatch):
    from wlm.alerts.rules import AlertPolicy, AlertSignal, evaluate_alerts

    client, telemetry = api
    raw = telemetry["raw"]
    monkeypatch.setattr(_ConstantModel, "predict", lambda self, x: np.full(len(x), 10.0))
    payload = {"device_id": "tank-01", "as_of": raw.ts.iloc[-1].isoformat()}
    cutoff = raw.ts.iloc[-1].floor("15min")
    policy = AlertPolicy.load()

    def check_warning():
        response = client.post("/v1/forecast", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert pd.Timestamp(data["as_of"]) == cutoff
        levels = {f["horizon_h"]: f["pred_level_pct"] for f in data["forecasts"]}
        eta = data["autonomy"]["forecast_eta_h"]
        assert eta is not None
        signal = AlertSignal(
            device_id=data["device_id"],
            level_pct=data["level_now_pct"],
            volume_l=float(raw.loc[raw.ts == cutoff, "volume_l"].iloc[0]),
            autonomy_profile_h=data["autonomy"]["profile_h"],
            forecast_eta_h=eta,
            forecast_6h_pct=levels[6],
            forecast_24h_pct=levels[24],
            low_confidence=data["data_quality"]["low_confidence"],
            diagnoses=("normal",) * 3,
        )
        alerts = {item.alert_type for item in evaluate_alerts(signal, policy)}
        return levels, eta, "LEVEL_LOW_PREDICTED" in alerts

    assert check_warning()[-1]
    raw.loc[raw.ts.between(cutoff - pd.Timedelta(minutes=29), cutoff), "distance_cm"] = 30.0
    response = client.post("/v1/forecast", json=payload)
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "sensor_fault"


def test_sensor_fault_suppresses_optimistic_forecast(api):
    client, telemetry = api
    telemetry["raw"]["distance_cm"] = 42.0
    response = client.post("/v1/forecast", json={"device_id": "tank-01"})
    assert response.status_code == 409
    quality = response.json()["detail"]["data_quality"]
    assert quality["sensor_fault"] == "sensor_frozen"
    assert quality["low_confidence"] is True


@pytest.mark.parametrize("endpoint", ["forecast", "anomaly"])
def test_empty_completed_bucket_is_reported_and_later_inference_recovers(api, endpoint):
    client, telemetry = api
    raw = telemetry["raw"]
    end = raw.ts.max().floor("15min")
    missing = end - pd.Timedelta(minutes=15)
    telemetry["raw"] = raw.loc[
        ~raw.ts.between(missing - pd.Timedelta(minutes=15), missing, inclusive="right")
    ]
    response = client.post(f"/v1/{endpoint}", json={"as_of": missing.isoformat()})
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "missing_bucket"
    assert client.post(f"/v1/{endpoint}", json={"as_of": end.isoformat()}).status_code == 200


@pytest.mark.parametrize("critical", [15.0, 20.0])
def test_forecast_keeps_positive_eta_and_policy_threshold(api, monkeypatch, critical):
    from wlm.alerts.rules import AlertPolicy

    client, telemetry = api
    policy = AlertPolicy.load()
    policy.thresholds["level_critical_pct"] = critical
    monkeypatch.setattr(AlertPolicy, "load", staticmethod(lambda: policy))
    monkeypatch.setattr(_ConstantModel, "predict", lambda self, x: np.zeros(len(x)))
    raw = telemetry["raw"]
    raw["level_pct"] = critical + 0.1
    raw["volume_l"] = raw.level_pct * 11.78
    response = client.post("/v1/forecast", json={"device_id": "tank-01"})
    assert response.status_code == 200
    autonomy = response.json()["autonomy"]
    assert autonomy["critical_pct"] == critical
    assert autonomy["forecast_eta_h"] == pytest.approx(6 * 0.1 / (critical + 0.1))
