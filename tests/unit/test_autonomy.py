"""Unit tests for remaining autonomy estimation models A1, A2, and A3."""

from __future__ import annotations

import pandas as pd
import pytest

from wlm.models.autonomy import (
    DEFAULT_CAPACITY_L,
    DEFAULT_CRITICAL_PCT,
    compute_a1_current_rate,
    compute_a2_profile_based,
    compute_a3_forecast_crossing,
    compute_all_autonomy,
)


def _make_dummy_profile() -> pd.DataFrame:
    rows = []
    for h in range(24):
        for is_wknd in (False, True):
            rows.append(
                {
                    "local_hour": h,
                    "is_weekend": is_wknd,
                    "expected_outflow_lph": 20.0,
                }
            )
    return pd.DataFrame(rows)


def test_a1_current_rate_zero_when_below_critical():
    v_crit = DEFAULT_CAPACITY_L * (DEFAULT_CRITICAL_PCT / 100.0)
    # At or below critical volume
    assert compute_a1_current_rate(v_crit, 10.0) == 0.0
    assert compute_a1_current_rate(v_crit - 10.0, 10.0) == 0.0


def test_a1_current_rate_normal_and_floor():
    v_crit = DEFAULT_CAPACITY_L * 0.15  # ~176.7 L
    vol_now = v_crit + 100.0  # 100 L usable

    # Normal drain rate 20 L/h -> 5 hours
    eta = compute_a1_current_rate(vol_now, 20.0)
    assert eta == pytest.approx(5.0)

    # Very low rate 0.5 L/h -> floored at 2.0 L/h -> 100 / 2 = 50 hours
    eta_floored = compute_a1_current_rate(vol_now, 0.5)
    assert eta_floored == pytest.approx(50.0)

    # Extremely high volume -> capped at 72.0 h
    eta_capped = compute_a1_current_rate(v_crit + 500.0, 1.0)
    assert eta_capped == 72.0


def test_a2_profile_based():
    profile = _make_dummy_profile()
    v_crit = DEFAULT_CAPACITY_L * 0.15
    start_t = pd.Timestamp("2026-03-01 10:00:00", tz="UTC")

    # Below critical
    assert compute_a2_profile_based(v_crit - 1.0, start_t, profile) == 0.0

    # 40 L usable at constant 20 L/h -> 2.0 hours
    vol_now = v_crit + 40.0
    eta = compute_a2_profile_based(vol_now, start_t, profile)
    assert eta == pytest.approx(2.0, abs=0.25)

    # Huge volume -> capped at 72 hours
    eta_capped = compute_a2_profile_based(v_crit + 5000.0, start_t, profile)
    assert eta_capped == 72.0


def test_a3_forecast_crossing():
    # Already below critical
    assert compute_a3_forecast_crossing(10.0, 8.0, 5.0, critical_pct=15.0) == 0.0

    # Crosses in segment 1: [0, 6h]
    # l0 = 25, l6 = 5. Target 15 is halfway -> t = 3.0h
    t1 = compute_a3_forecast_crossing(25.0, 5.0, 2.0, critical_pct=15.0)
    assert t1 == pytest.approx(3.0)

    # Crosses in segment 2: [6h, 24h]
    # l0 = 30, l6 = 20, l24 = 10. Target 15 is halfway in segment 2 -> 6 + 9 = 15h
    t2 = compute_a3_forecast_crossing(30.0, 20.0, 10.0, critical_pct=15.0)
    assert t2 == pytest.approx(15.0)

    # No crossing (stays above 15%)
    t_none = compute_a3_forecast_crossing(50.0, 40.0, 30.0, critical_pct=15.0)
    assert t_none is None


def test_compute_all_autonomy():
    profile = _make_dummy_profile()
    as_of = pd.Timestamp("2026-03-01 12:00:00", tz="UTC")
    estimates = compute_all_autonomy(
        level_now=30.0,
        volume_l_now=353.4,
        as_of=as_of,
        recent_outflow_lph=15.0,
        f6=20.0,
        f24=10.0,
        profile=profile,
        critical_pct=15.0,
    )
    assert estimates.a1_current_rate_hours > 0.0
    assert estimates.a2_profile_hours > 0.0
    assert estimates.a3_forecast_eta_hours == pytest.approx(15.0)


def test_find_critical_crossings():
    from wlm.training.evaluate_early_warning import find_critical_crossings

    # Create synthetic series with one true crossing and one dropout
    t0 = pd.Timestamp("2026-03-01 00:00:00", tz="UTC")
    rows = []
    # 10 hours above 15% (level 50%)
    for i in range(40):
        rows.append({"ts": t0 + pd.Timedelta(minutes=15 * i), "level_pct": 50.0, "sensor_ok": True})
    # Drop to 10% (first crossing)
    t_cross = t0 + pd.Timedelta(hours=10)
    rows.append({"ts": t_cross, "level_pct": 10.0, "sensor_ok": True})
    rows.append({"ts": t_cross + pd.Timedelta(minutes=15), "level_pct": 9.0, "sensor_ok": True})

    # Stays below for 2 hours, then brief dropout to 0% (sensor_ok=False)
    rows.append({"ts": t_cross + pd.Timedelta(hours=2), "level_pct": 0.0, "sensor_ok": False})

    # Refills above 15% for only 1 hour (less than min_above_hours=6)
    t_refill = t_cross + pd.Timedelta(hours=3)
    for i in range(4):
        rows.append(
            {"ts": t_refill + pd.Timedelta(minutes=15 * i), "level_pct": 30.0, "sensor_ok": True}
        )
    # Dips again to 12% - should NOT count as new crossing because it was not above for >= 6h
    rows.append({"ts": t_refill + pd.Timedelta(hours=1), "level_pct": 12.0, "sensor_ok": True})

    df = pd.DataFrame(rows)
    crossings = find_critical_crossings(df, critical_pct=15.0, min_above_hours=6.0)

    assert len(crossings) == 1
    assert crossings[0] == t_cross
