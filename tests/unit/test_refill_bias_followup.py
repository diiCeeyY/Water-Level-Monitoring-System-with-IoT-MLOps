import numpy as np
import pandas as pd
from scripts.check_refill_bias import corrections


def test_conditioned_bias_waits_for_matured_truth_and_preserves_low_levels():
    n = 220
    frame = pd.DataFrame(
        {
            "level": 70.0,
            "target_level_24h": 55.0,
            "usable_truth": True,
        },
        index=range(n),
    )
    frame.loc[n - 1, "level"] = 30.0
    predictions = np.full(n, 50.0)
    eligible = frame.level.ge(40)
    delta = corrections(frame, predictions, eligible)

    assert delta.iloc[:191].eq(0).all()
    assert delta.iloc[191:-1].eq(3).all()
    assert delta.iloc[-1] == 0

    future = frame.copy()
    future.loc[124:, "target_level_24h"] = 10
    pd.testing.assert_series_equal(corrections(future, predictions, eligible), delta)


def test_offline_blend_preserves_low_and_missing_levels_and_limits_predictions():
    from scripts.check_refill_transfer import guarded_ensemble

    level = pd.Series([39.9, np.nan, 40, 80, 50])
    incumbent = np.array([22, 32, 55, 99, 0])
    candidate = np.array([99, 99, 65, 100, -10])
    actual = guarded_ensemble(level, incumbent, candidate, 2)
    np.testing.assert_allclose(actual, [22, 32, 62, 100, 0])


def test_24h_normal_bias_gate_keeps_both_three_point_boundaries():
    from scripts.check_refill_transfer import summarize_horizon

    rows = pd.DataFrame(
        dict(
            target_time=[pd.Timestamp("2026-09-01T00:00Z")],
            level_now=50.0,
            y_true=60.0,
            y_persist=50.0,
            y_seasonal=50.0,
        )
    )
    events = pd.DataFrame(columns=["event_type"])
    for bias in (-3.01, -3, 3, 3.01):
        metrics = summarize_horizon(rows.assign(y_pred=60 + bias), events, "24h")
        assert metrics["normal_bias_limit_pp"] == 3
        assert metrics["normal_bias_passed"] == (abs(bias) <= 3)


def test_calibration_centers_actual_guarded_output_after_clipping():
    from scripts.check_refill_transfer import calibrate_guarded, guarded_ensemble

    level = pd.Series([30.0, 60.0, 95.0])
    incumbent = np.array([20.0, 50.0, 99.0])
    challenger = np.array([90.0, 60.0, 99.0])
    actual = np.array([23.0, 57.0, 99.0])
    offset = calibrate_guarded(level, incumbent, challenger, actual)
    predicted = guarded_ensemble(level, incumbent, challenger, offset)
    np.testing.assert_allclose(predicted, [20, 59, 100])
    assert abs((predicted - actual).mean()) < 1e-8


def test_feedback_only_uses_matured_forecasts_and_observed_operating_levels():
    from scripts.check_refill_transfer import feedback_forecast

    from wlm.tank import load_tank_config

    tank = load_tank_config()
    level = pd.Series(70.0, index=range(200))
    learned = np.full(200, 50.0)
    result = feedback_forecast(level, learned, tank)
    assert result.iloc[:119].eq(60).all()
    assert result.iloc[119] == 61
    level.iloc[120:] = 10
    learned[120:] = 90
    changed = feedback_forecast(level, learned, tank)
    pd.testing.assert_series_equal(changed.iloc[:120], result.iloc[:120])
    assert changed.iloc[120] == (62.5 + 90) / 2 + 1


def test_normal_bias_pass_cannot_override_pooled_bias_failure():
    from scripts.check_refill_transfer import offline_gate_failures

    result = {
        "incumbent": {"model_mae_pp": 20},
        "feedback": {
            "model_mae_pp": 18,
            "low_level_model_mae_pp": 14,
            "baseline_mae_pp": {"persistence": 25},
            "low_level_baseline_mae_pp": {"persistence": 30},
            "normal_bias_limit_pp": 3,
            "normal_bias_pp": -2.9,
            "pooled_bias_pp": 2.01,
        },
    }
    failures = offline_gate_failures(result)
    assert len(failures) == 1 and "Condition C failed" in failures[0]
    result["feedback"]["pooled_bias_pp"] = 2
    assert offline_gate_failures(result) == []
