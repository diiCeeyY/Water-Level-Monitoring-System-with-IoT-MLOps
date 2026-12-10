from __future__ import annotations

import pandas as pd

from wlm.validation.sealed_eval import _attach_grid_volume, summarize_horizon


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
