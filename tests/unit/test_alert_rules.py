from __future__ import annotations

from dataclasses import replace

from wlm.alerts.rules import AlertPolicy, AlertSignal, evaluate_alerts, rearmed_alert_types


def _signal(**overrides) -> AlertSignal:
    signal = AlertSignal(
        device_id="tank-01",
        level_pct=50,
        volume_l=589,
        autonomy_profile_h=30,
        autonomy_current_rate_h=30,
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


def test_current_rate_is_display_only_and_recurrent_crossings_have_no_fabricated_eta():
    policy = AlertPolicy.load()
    signal = _signal(autonomy_current_rate_h=5.5, level_pct=34)
    assert not evaluate_alerts(signal, policy)
    signal = replace(signal, recurring_low=True, safe_forecast_streak=2)
    (warning,) = evaluate_alerts(signal, policy)
    assert warning.alert_type == "LEVEL_LOW_PREDICTED"
    assert warning.payload["basis"] == "recurring_demand"
    assert "window_hours" not in warning.payload
    assert "hours" not in warning.message
    assert "eta_h" not in warning.payload
    assert "LEVEL_LOW_PREDICTED" not in rearmed_alert_types(signal, policy)
    assert not evaluate_alerts(replace(signal, low_confidence=True), policy)


def test_failed_attempt_count_overrides_duplicate_inference_steps():
    policy = AlertPolicy.load()
    repeated = _signal(diagnoses=("pump_no_flow",) * 2, failed_pump_attempts=1)
    assert not evaluate_alerts(repeated, policy)
    assert (
        evaluate_alerts(replace(repeated, failed_pump_attempts=2), policy)[0].alert_type
        == "PUMP_NO_FLOW"
    )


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


def test_confirmed_no_flow_cannot_turn_autonomy_into_a_forecast_crossing():
    policy = AlertPolicy.load()
    signal = _signal(autonomy_profile_h=9, diagnoses=("pump_no_flow",) * 2, safe_forecast_streak=2)
    alerts = {a.alert_type for a in evaluate_alerts(signal, policy)}
    assert {"AUTONOMY_LOW", "PUMP_NO_FLOW"} <= alerts
    assert "LEVEL_LOW_PREDICTED" not in alerts
    assert "LEVEL_LOW_PREDICTED" in rearmed_alert_types(signal, policy)
    signal = replace(signal, forecast_eta_h=12)
    predicted = {a.alert_type: a for a in evaluate_alerts(signal, policy)}
    assert predicted["LEVEL_LOW_PREDICTED"].payload["eta_h"] == 12


def test_imminent_crossing_never_displays_zero_hours():
    signal = _signal(level_pct=15.1, forecast_eta_h=0.0397, forecast_6h_pct=0)
    alerts = evaluate_alerts(signal, AlertPolicy.load())
    warning = next(a for a in alerts if a.alert_type == "LEVEL_LOW_PREDICTED")
    assert "less than 0.1 h" in warning.message
    assert warning.payload["eta_h"] == signal.forecast_eta_h
