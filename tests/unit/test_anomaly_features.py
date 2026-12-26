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


@pytest.mark.parametrize(
    ("distances", "confirmed"),
    [([25.9, 2.0, 26.2], True), ([25.9, 2.0, 2.0], False), ([25.9, 3.0, 26.2], False)],
)
def test_clipped_spike_requires_recovery(distances, confirmed):
    ts = pd.date_range("2026-07-01", periods=3, freq="min", tz="UTC")
    raw = pd.DataFrame(dict(ts=ts, distance_cm=distances, sensor_ok=True))
    result = raw_diagnostics(raw, raw.ts)
    assert result.spike_confirmed.tolist() == [False, False, confirmed]


def test_continuous_drain_preserves_minute_history_and_ignores_future():
    from wlm.features.drain import drain_evidence

    ts = pd.date_range("2026-07-01", periods=361, freq="min", tz="UTC")
    raw = pd.DataFrame(
        dict(ts=ts, volume_l=700 - np.arange(len(ts)) * 4 / 60, pump_on=False, sensor_ok=True)
    )
    grid = raw.ts.iloc[::15]
    steady, _, _ = drain_evidence(raw, grid)
    assert steady[20] >= 12
    prefix, _, _ = drain_evidence(raw.iloc[:301], grid.iloc[:21])
    np.testing.assert_allclose(steady[:21], prefix)
    raw["pump_on"] = True
    assert not drain_evidence(raw, grid)[0].any()


def test_burst_evidence_resets_after_flow_stops():
    from wlm.features.drain import drain_evidence

    ts = pd.date_range("2026-07-01", periods=91, freq="min", tz="UTC")
    volume = 950 - 2 * np.minimum(np.arange(len(ts)), 60)
    raw = pd.DataFrame(dict(ts=ts, volume_l=volume, pump_on=False, sensor_ok=True))
    _, burst, flow = drain_evidence(raw, raw.ts.iloc[::15])
    assert burst[4] >= 12
    assert flow[4] == 120
    assert burst[5] == 0
    assert flow[5] == 0


@pytest.mark.parametrize(
    ("flow_lph", "expected"),
    [(172.0, "leak_suspected"), (190.0, "unexpected_consumption")],
)
def test_burst_rate_estimate_resolves_surge_boundary(flow_lph, expected):
    from wlm.features.drain import drain_evidence
    from wlm.models.rules import diagnose_row

    ts = pd.date_range("2026-07-01", periods=61, freq="min", tz="UTC")
    volume = 950 - flow_lph * np.arange(len(ts)) / 60
    raw = pd.DataFrame(dict(ts=ts, volume_l=volume, pump_on=False, sensor_ok=True))
    _, burst, flow = drain_evidence(raw, raw.ts.iloc[::15])
    assert burst[3] >= 12
    assert diagnose_row({"burst_log_ratio": burst[3], "burst_flow_lph": flow[3]}) == expected


def test_slow_loss_requires_consecutive_support_at_the_same_rate():
    from wlm.features.drain import _recent_support

    # A positive estimate at 4 L/h must not revive earlier evidence at 7 L/h.
    scores = np.array([[-1, 16], [1, -1], [-1, 1], [-1, 2], [0, 0]])
    assert _recent_support(scores).tolist() == [
        [False, False],
        [False, False],
        [False, False],
        [False, True],
        [False, False],
    ]


def test_dropout_crossing_grid_boundary_keeps_its_completed_invalid_window():
    from wlm.models.rules import diagnose_row

    time = pd.date_range("2026-07-01", periods=76, freq="min", tz="UTC")
    raw = pd.DataFrame(dict(ts=time, distance_cm=50 + np.arange(len(time)) / 100, sensor_ok=True))
    raw.loc[51:72, "sensor_ok"] = False
    ticks = time[[60, 75]]
    result = raw_diagnostics(raw, ticks)
    assert result.invalid_15m.tolist() == [False, True]
    assert result.iloc[-1].invalid_frac_1h < 0.5
    assert diagnose_row(result.iloc[-1]) == "sensor_invalid"
    assert not raw_diagnostics(raw.drop(index=range(55, 64)), ticks).invalid_15m.any()
    pd.testing.assert_frame_equal(result.iloc[:1], raw_diagnostics(raw.iloc[:61], ticks[:1]))


def test_miss_audit_excludes_recovery_samples_and_keeps_scored_misses():
    from scripts.check_anomaly_seeds import missed_observations

    from wlm.training.split import load_split_boundaries

    t = pd.date_range(load_split_boundaries().test_start, periods=3, freq="min")
    events = pd.DataFrame(
        dict(
            event_type=["sensor_spike", "supply_outage"],
            start_time=t[:2],
            end_time=t[1:],
        )
    )
    raw = pd.DataFrame(dict(ts=t[1:], pump_on=[False, True], sensor_ok=True, level_pct=55))
    delays = {"sensor_spike": [None], "supply_outage": [None]}
    audit = missed_observations(raw, events, {"first_detection_minutes": delays})
    assert audit[0]["samples"] == 0
    assert audit[1]["samples"] == 1
    assert audit[1]["pump_on_samples"] == 0
    assert delays == {"sensor_spike": [None], "supply_outage": [None]}
