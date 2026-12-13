"""Unit tests for anomaly feature extraction (src/wlm/features/anomaly.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wlm.features.anomaly import (
    ANOMALY_FEATURE_COLS,
    build_anomaly_features,
    compute_raw_window_stats,
)
from wlm.features.telemetry import raw_diagnostics


def test_compute_raw_window_stats_detects_zero_noise_and_spikes():
    # 60 minutes of readings from 00:01 to 01:00
    times = pd.date_range("2026-07-01T00:01:00Z", periods=60, freq="1min")
    # First 30 min has constant distance 50.0 (zero noise)
    # Then a spike to 100.0 at minute 31
    dists = np.full(60, 50.0)
    dists[31] = 100.0

    raw = pd.DataFrame(
        {
            "device_id": "tank-01",
            "ts": times,
            "distance_cm": dists,
            "level_pct": 50.0,
            "volume_l": 500.0,
            "pump_on": False,
            "sensor_ok": True,
        }
    )

    grid_times = [pd.Timestamp("2026-07-01T01:00:00Z")]
    stats = compute_raw_window_stats(raw, grid_times)

    assert len(stats) == 1
    # Max abs step should catch the 50 cm jump to 100
    assert stats.loc[0, "max_abs_step_1h"] == pytest.approx(50.0)
    assert stats.loc[0, "invalid_frac_1h"] == pytest.approx(0.0)


def test_raw_diagnostics_detects_stuck_sensor_within_15_minutes():
    times = pd.date_range("2026-07-01T00:01:00Z", periods=16, freq="1min")
    raw = pd.DataFrame(
        {
            "device_id": "tank-01",
            "ts": times,
            "distance_cm": np.full(16, 4.0),
            "level_pct": 96.0,
            "sensor_ok": True,
            "pump_on": False,
        }
    )

    stats = raw_diagnostics(raw, [pd.Timestamp("2026-07-01T00:16:00Z")])

    assert stats.loc[0, "dist_std_15m"] == pytest.approx(0.0)
    assert np.isnan(stats.loc[0, "dist_std_30m"])


def test_raw_diagnostics_marks_recovery_after_a_stuck_high_sensor():
    times = pd.date_range("2026-07-01T00:01:00Z", periods=16, freq="1min")
    distances = np.full(16, 4.0)
    levels = np.full(16, 96.0)
    distances[-1] = 70.0
    levels[-1] = 37.0
    raw = pd.DataFrame(
        {
            "device_id": "tank-01",
            "ts": times,
            "distance_cm": distances,
            "level_pct": levels,
            "sensor_ok": True,
            "pump_on": False,
        }
    )

    stats = raw_diagnostics(raw, [pd.Timestamp("2026-07-01T00:45:00Z")])

    assert stats.loc[0, "blocked_sensor_recovery"]


def test_build_anomaly_features_contains_all_required_columns():
    times = pd.date_range("2026-07-01T00:00:00Z", periods=96, freq="15min")
    levels = 80.0 - np.linspace(0, 10, 96)
    grid = pd.DataFrame(
        {
            "device_id": "tank-01",
            "time": times,
            "level": levels,
            "volume_l": levels * 11.78,
            "pump_frac": 0.0,
            "valid_count": 15,
            "message_count": 15,
            "valid_frac": 1.0,
        }
    )

    features = build_anomaly_features(grid)
    for col in ANOMALY_FEATURE_COLS:
        assert col in features.columns, f"Missing anomaly feature column {col}"
    assert len(features) == len(grid)


def test_frozen_rule_requires_enough_recent_identical_readings():
    times = pd.date_range("2027-01-01T00:00:00Z", periods=62, freq="min")
    raw = pd.DataFrame({"ts": times, "distance_cm": 42.0, "sensor_ok": True})
    raw.loc[:30, "distance_cm"] = 50.0
    raw.loc[61, "distance_cm"] = 80.0
    target = times[60]
    stats = compute_raw_window_stats(raw, [target])
    assert stats.at[0, "frozen_30m"]
    assert stats.at[0, "dist_nunique_1h"] == 2
    raw.loc[31:37, "sensor_ok"] = False
    assert not compute_raw_window_stats(raw, [target]).at[0, "frozen_30m"]


def test_fast_samples_do_not_establish_half_hour_coverage():
    times = pd.date_range("2027-01-01T00:00:00Z", periods=48, freq="5s")
    raw = pd.DataFrame({"ts": times, "distance_cm": 42.0, "sensor_ok": True})
    stats = compute_raw_window_stats(raw, [times[-1]])
    assert not stats.at[0, "frozen_30m"]
    assert pd.isna(stats.at[0, "dist_std_30m"])
