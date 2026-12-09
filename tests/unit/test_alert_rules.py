from __future__ import annotations

from dataclasses import replace

from wlm.alerts.rules import AlertPolicy, AlertSignal, evaluate_alerts, rearmed_alert_types


def _signal(**overrides) -> AlertSignal:
    signal = AlertSignal(
        device_id="tank-01",
        level_pct=50,
        volume_l=589,
        autonomy_profile_h=30,
        forecast_eta_h=None,
        forecast_6h_pct=45,
        forecast_24h_pct=35,
        low_confidence=False,
        diagnoses=("normal", "normal", "normal"),
    )
    return replace(signal, **overrides)


def test_critical_level_takes_precedence_over_warning():
    policy = AlertPolicy.load()

    candidates = evaluate_alerts(_signal(level_pct=14), policy)

    assert [item.alert_type for item in candidates] == ["LEVEL_CRITICAL"]


def test_predicted_level_alert_is_suppressed_for_low_confidence_data():
    policy = AlertPolicy.load()
    signal = _signal(forecast_eta_h=5, low_confidence=True)

    assert "LEVEL_LOW_PREDICTED" not in {
        item.alert_type for item in evaluate_alerts(signal, policy)
    }


def test_autonomy_warning_is_gated_by_pump_failure_or_low_level():
    policy = AlertPolicy.load()

    assert "AUTONOMY_LOW" not in {
        item.alert_type for item in evaluate_alerts(_signal(autonomy_profile_h=8), policy)
    }
    assert "AUTONOMY_LOW" in {
        item.alert_type
        for item in evaluate_alerts(_signal(autonomy_profile_h=8, level_pct=24), policy)
    }


def test_leak_requires_two_recent_diagnoses_and_pump_requires_consecutive_steps():
    policy = AlertPolicy.load()

    leak_types = {
        item.alert_type
        for item in evaluate_alerts(
            _signal(diagnoses=("leak_suspected", "normal", "leak_suspected")), policy
        )
    }
    single_pump_types = {
        item.alert_type
        for item in evaluate_alerts(_signal(diagnoses=("pump_no_flow", "normal", "normal")), policy)
    }
    persistent_pump_types = {
        item.alert_type
        for item in evaluate_alerts(
            _signal(
                diagnoses=("pump_no_flow", "pump_no_flow", "normal"),
                autonomy_profile_h=8,
            ),
            policy,
        )
    }

    assert "ANOMALY_LEAK" in leak_types
    assert "PUMP_NO_FLOW" not in single_pump_types
    assert {"PUMP_NO_FLOW", "AUTONOMY_LOW"} <= persistent_pump_types


def test_rearm_uses_hysteresis_and_recovery_windows():
    policy = AlertPolicy.load()
    signal = _signal(
        level_pct=36,
        safe_forecast_streak=2,
        normal_streak_hours=6,
        healthy_sensor_streak_hours=1,
        refill_recovered=True,
    )

    rearmed = rearmed_alert_types(signal, policy)

    assert {
        "LEVEL_WARNING",
        "LEVEL_CRITICAL",
        "LEVEL_LOW_PREDICTED",
        "PUMP_NO_FLOW",
        "ANOMALY_LEAK",
        "ANOMALY_CONSUMPTION",
        "SENSOR_FROZEN",
    } <= rearmed


def test_data_time_rules_do_not_resolve_live_device_offline_alerts():
    policy = AlertPolicy.load()

    assert "DEVICE_OFFLINE" not in rearmed_alert_types(_signal(), policy)
    assert "DEVICE_OFFLINE" in rearmed_alert_types(_signal(offline=False), policy)
