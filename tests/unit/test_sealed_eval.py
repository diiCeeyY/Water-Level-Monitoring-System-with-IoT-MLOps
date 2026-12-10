from __future__ import annotations

import numpy as np
import pandas as pd

from wlm.models.bundle import ForecastBundle
from wlm.validation.sealed_eval import (
    _attach_grid_volume,
    replay_production_alerts,
    summarize_horizon,
)


class _ConstantModel:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), 50.0)


def test_attach_grid_volume_adds_serving_volume_by_timestamp() -> None:
    times = pd.date_range("2026-09-14T12:00:00Z", periods=2, freq="15min")
    features = pd.DataFrame({"time": times, "level": [50.0, 49.0]})
    grid = pd.DataFrame({"time": times, "volume_l": [589.0, 577.22]})

    enriched = _attach_grid_volume(features, grid)

    assert enriched["volume_l"].tolist() == [589.0, 577.22]
    assert "volume_l" not in features


def test_summarize_horizon_applies_naive_low_level_and_regime_gates() -> None:
    target_times = pd.date_range("2026-09-14T12:00:00Z", periods=4, freq="h")
    predictions = pd.DataFrame(
        {
            "target_time": target_times,
            "level_now": [50.0, 35.0, 30.0, 20.0],
            "y_true": [60.0, 45.0, 20.0, 10.0],
            "y_pred": [59.0, 43.0, 23.0, 11.0],
            "y_persist": [58.0, 42.0, 18.0, 14.0],
            "y_seasonal": [61.0, 47.0, 19.0, 15.0],
        }
    )
    events = pd.DataFrame(
        {
            "event_type": ["supply_outage"],
            "start_time": [target_times[-1]],
            "end_time": [target_times[-1] + pd.Timedelta(minutes=15)],
        }
    )

    report = summarize_horizon(predictions, events, "6h")

    assert report["best_baseline"] == "seasonal_naive"
    assert report["mae_beats_best_naive"] is True
    assert report["low_level_mae_not_worse_than_best_naive"] is True
    assert report["normal_bias_pp"] == 0.0
    assert report["normal_bias_passed"] is True
    assert report["outage_rows"] == 1
    assert report["outage_bias_pp"] == 1.0
    assert report["pooled_bias_within_old_2pp_gate"] is True


def test_production_alert_replay_runs_without_a_critical_crossing() -> None:
    times = pd.date_range("2026-09-14T00:00:00Z", periods=96, freq="15min")
    level = np.full(len(times), 50.0)
    raw = pd.DataFrame(
        {
            "device_id": "tank-1",
            "ts": times,
            "level_pct": level,
            "volume_l": level * 11.78,
            "pump_on": False,
            "sensor_ok": True,
        }
    )
    forecast_features = pd.DataFrame(
        {
            "device_id": "tank-1",
            "time": times,
            "level": level,
            "volume_l": level * 11.78,
            "outflow_lph_1h": 18.0,
            "valid_frac": 1.0,
        }
    )
    anomaly_features = pd.DataFrame({"time": times, "level": level})
    profile = pd.DataFrame(
        [
            {"local_hour": hour, "is_weekend": weekend, "expected_outflow_lph": 18.0}
            for hour in range(24)
            for weekend in (False, True)
        ]
    )
    forecast_6h = ForecastBundle(_ConstantModel(), "6h", [], profile, "wlm-forecast-6h")
    forecast_24h = ForecastBundle(_ConstantModel(), "24h", [], profile, "wlm-forecast-24h")

    report = replay_production_alerts(
        raw,
        forecast_features,
        anomaly_features,
        forecast_6h,
        forecast_24h,
        test_start=times[0],
        test_end=times[-1] + pd.Timedelta(minutes=15),
    )

    assert report["status"] == "NOT VERIFIED"
    assert report["critical_crossings"] == []
    assert report["false_alarms_per_week"] == 0.0
