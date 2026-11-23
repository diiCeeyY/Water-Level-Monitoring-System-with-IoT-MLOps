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
