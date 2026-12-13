import numpy as np
import pandas as pd

from wlm.features.forecasting import (
    build_forecasting_features,
    fit_consumption_profile,
)


def _grid(rows=1200):
    time = pd.date_range("2026-07-01", periods=rows, freq="15min", tz="UTC")
    level = 80 - np.arange(rows) * 0.01
    return pd.DataFrame(
        {
            "device_id": "tank-01",
            "time": time,
            "level": level,
            "volume_l": level * 11.78,
            "pump_frac": np.where(np.arange(rows) % 96 < 4, 1.0, 0.0),
            "valid_frac": 1.0,
            "valid_count": 15,
            "message_count": 15,
        }
    )


def test_future_mutations_do_not_change_features_at_prediction_time():
    grid = _grid()
    timestamp = grid.loc[800, "time"]
    before = build_forecasting_features(grid)

    changed = grid.copy()
    future = changed["time"].gt(timestamp)
    changed.loc[future, "level"] = 5.0
    changed.loc[future, "volume_l"] = 5.0 * 11.78
    after = build_forecasting_features(changed)

    input_columns = [column for column in before.columns if not column.startswith("target_level_")]
    row_before = before.loc[before["time"].eq(timestamp), input_columns].reset_index(drop=True)
    row_after = after.loc[after["time"].eq(timestamp), input_columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(row_before, row_after)


def test_targets_are_only_the_requested_future_levels():
    grid = _grid()
    features = build_forecasting_features(grid)

    assert features.loc[100, "target_level_6h"] == grid.loc[124, "level"]
    assert features.loc[100, "target_level_24h"] == grid.loc[196, "level"]
    assert pd.isna(features.loc[len(features) - 1, "target_level_6h"])
    assert pd.isna(features.loc[len(features) - 1, "target_level_24h"])


def test_consumption_profile_uses_training_rows_only():
    grid = _grid()
    train_end = grid.loc[800, "time"]
    baseline = fit_consumption_profile(grid, train_end=train_end)

    changed = grid.copy()
    changed.loc[changed["time"].gt(train_end), "volume_l"] = 1_000_000
    changed_profile = fit_consumption_profile(changed, train_end=train_end)

    pd.testing.assert_frame_equal(baseline, changed_profile)
    assert len(baseline) == 48
    assert baseline["expected_outflow_lph"].ge(0).all()


def test_consumption_profile_excludes_warmup_rows():
    grid = _grid()
    train_start = grid.loc[500, "time"]
    train_end = grid.loc[800, "time"]
    baseline = fit_consumption_profile(
        grid,
        train_start=train_start,
        train_end=train_end,
    )

    changed = grid.copy()
    changed.loc[changed["time"].lt(train_start), "volume_l"] = 1_000_000
    changed_profile = fit_consumption_profile(
        changed,
        train_start=train_start,
        train_end=train_end,
    )

    pd.testing.assert_frame_equal(baseline, changed_profile)


def test_profiled_future_demand_is_known_from_training_profile_and_calendar():
    grid = _grid()
    profile = fit_consumption_profile(grid, train_end=grid.loc[800, "time"])

    features = build_forecasting_features(grid, profile=profile)

    assert features["expected_outflow_next6h_L"].notna().all()
    assert features["expected_outflow_next24h_L"].notna().all()
    assert features["expected_outflow_next24h_L"].ge(features["expected_outflow_next6h_L"]).all()
