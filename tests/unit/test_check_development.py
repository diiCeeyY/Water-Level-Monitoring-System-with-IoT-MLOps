from types import SimpleNamespace

import pandas as pd
from scripts import check_development as dev
from scripts.check_development import summarize_warnings


def test_each_horizon_uses_its_own_profile_after_warmup(monkeypatch):
    times = pd.date_range("2040-01-01", periods=4, freq="15min", tz="UTC")
    six = SimpleNamespace(profile=pd.DataFrame({"rate": [5]}))
    day = SimpleNamespace(
        profile=pd.DataFrame({"rate": [20]}),
        horizon="24h",
        predict=lambda f: f.demand.to_numpy(),
    )

    def build(grid, profile):
        return grid.assign(demand=profile.rate.iloc[0] + grid.index)

    monkeypatch.setattr(dev, "build_forecasting_features", build)
    grid = pd.DataFrame({"time": times})
    first, second = dev._replay_models(grid, [six, day])
    assert first is six
    subset = build(grid, six.profile).iloc[[3, 1]].reset_index(drop=True)
    assert second.predict(subset).tolist() == [23, 21]
    day.profile = six.profile.copy()
    assert dev._replay_models(grid, [six, day])[1] is day


def test_reused_and_late_predictions_do_not_count_as_new_timely_decisions():
    warnings = {
        "critical_crossings": [
            {"crossing_time": "2040-01-01T12:00Z"},
            {"crossing_time": "2040-01-02T12:00Z"},
        ],
        "decisions": [
            {"time": "2040-01-01T06:00Z", "alert_type": "LEVEL_LOW_PREDICTED"},
            {"time": "2040-01-02T01:00Z", "alert_type": "PUMP_NO_FLOW"},
            {"time": "2040-01-02T06:00:01Z", "alert_type": "LEVEL_LOW_PREDICTED"},
        ],
    }
    assert dev.predicted_warning_counts(warnings) == {
        "predicted_only_timely": 2,
        "timely_since_previous_crossing": 1,
    }


def test_summarize_warnings_reports_missed_crossings():
    result = summarize_warnings(
        {
            "warnings": {
                "status": "FAIL",
                "critical_crossings": [
                    {"lead_time_hours": 8.0, "meets_6h_target": True},
                    {"lead_time_hours": 0.5, "meets_6h_target": False},
                ],
                "false_alarms_per_week": 0.0,
            }
        }
    )

    assert result == {
        "status": "FAIL",
        "critical_crossings": 2,
        "timely_crossings": 1,
        "minimum_lead_hours": 0.5,
        "false_alarms_per_week": 0.0,
    }
