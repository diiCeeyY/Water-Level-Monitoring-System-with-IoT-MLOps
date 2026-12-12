"""Unit tests for deterministic diagnosis rules (src/wlm/models/rules.py)."""

from __future__ import annotations

from wlm.models.rules import (
    DIAGNOSIS_LEAK,
    DIAGNOSIS_NORMAL,
    DIAGNOSIS_PUMP_NO_FLOW,
    DIAGNOSIS_SENSOR_BLOCKED,
    DIAGNOSIS_SENSOR_FROZEN,
    DIAGNOSIS_SENSOR_INVALID,
    DIAGNOSIS_SENSOR_SPIKE,
    DIAGNOSIS_SURGE,
    diagnose_row,
)


def test_diagnose_sensor_invalid_when_dropouts_exceed_half():
    row = {"invalid_frac_1h": 0.6, "dist_std_1h": 1.0}
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_INVALID


def test_diagnose_sensor_frozen_when_noise_is_zero():
    row = {"dist_std_1h": 0.005, "dist_nunique_1h": 1, "invalid_frac_1h": 0.0}
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_FROZEN


def test_diagnose_sensor_blocked_when_stuck_high():
    row = {
        "dist_std_1h": 0.05,
        "level": 95.0,
        "pump_frac_1h": 0.0,
        "invalid_frac_1h": 0.0,
    }
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_BLOCKED


def test_diagnose_sensor_spike_on_large_jump():
    row = {"max_abs_step_1h": 35.0, "dist_std_1h": 1.5, "invalid_frac_1h": 0.0}
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_SPIKE


def test_diagnose_pump_no_flow_dry_run():
    row = {
        "pump_frac_1h": 0.8,
        "d_level_1h": -0.5,
        "invalid_frac_1h": 0.0,
        "dist_std_1h": 1.0,
    }
    assert diagnose_row(row) == DIAGNOSIS_PUMP_NO_FLOW


def test_diagnose_leak_vs_surge():
    # Night drain or elevated continuous flow indicates a leak
    row_leak = {
        "dist_std_1h": 1.0,
        "min_outflow_6h": 6.5,
        "night_outflow_lph": 8.0,
    }
    assert diagnose_row(row_leak, is_anomalous=True) == DIAGNOSIS_LEAK

    # Daytime surge without continuous baseline
    row_surge = {
        "dist_std_1h": 1.0,
        "min_outflow_6h": 0.0,
        "night_outflow_lph": 0.0,
    }
    assert diagnose_row(row_surge, is_anomalous=True) == DIAGNOSIS_SURGE


def test_diagnose_normal():
    row = {"dist_std_1h": 0.8, "min_outflow_6h": 0.0, "invalid_frac_1h": 0.0}
    assert diagnose_row(row, is_anomalous=False) == DIAGNOSIS_NORMAL


def test_blockage_uses_last_half_hour_without_changing_frozen_or_leak_rules():
    row = {"dist_std_1h": 8.0, "dist_std_30m": 0.05, "level": 98.0}
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_BLOCKED
    assert diagnose_row(dict(row, dist_std_30m=0.10)) == DIAGNOSIS_NORMAL
    assert diagnose_row(dict(row, pump_frac_1h=0.05)) == DIAGNOSIS_NORMAL
    assert diagnose_row(dict(row, invalid_frac_1h=0.8)) == DIAGNOSIS_SENSOR_INVALID
    frozen = dict(row, dist_std_1h=0, dist_nunique_1h=1)
    assert diagnose_row(frozen) == DIAGNOSIS_SENSOR_FROZEN
    leak = dict(row, level=50, min_outflow_6h=6.5, night_outflow_lph=8.0)
    assert diagnose_row(leak, is_anomalous=True) == DIAGNOSIS_LEAK


def test_recent_freeze_precedes_blockage_but_invalid_signal_wins():
    row = {"frozen_30m": True, "level": 100, "dist_std_1h": 4, "dist_std_30m": 0}
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_FROZEN
    assert diagnose_row(dict(row, invalid_frac_1h=0.75)) == DIAGNOSIS_SENSOR_INVALID


def test_insufficient_coverage_does_not_trigger_flat_signal_rules():
    row = {"dist_std_1h": 0, "dist_nunique_1h": 1, "level": 99}
    assert (
        diagnose_row(dict(row, dist_std_30m=float("nan"), frozen_30m=float("nan")))
        == DIAGNOSIS_NORMAL
    )
    assert diagnose_row(row) == DIAGNOSIS_SENSOR_FROZEN
