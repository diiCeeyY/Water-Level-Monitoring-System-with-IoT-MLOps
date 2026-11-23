import numpy as np
import pandas as pd

from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid


def test_parquet_and_recent_window_paths_produce_the_same_features():
    timestamps = pd.date_range("2026-07-01T00:00:00Z", periods=9 * 24 * 60, freq="min")
    level = 80 - (np.arange(len(timestamps)) % 1000) * 0.01
    readings = pd.DataFrame(
        {
            "device_id": "tank-01",
            "ts": timestamps,
            "level_pct": level,
            "volume_l": level,
            "pump_on": [index % 96 < 4 for index in range(len(timestamps))],
            "sensor_ok": True,
        }
    )
    full_grid = resample_to_grid(readings)
    full_features = build_forecasting_features(full_grid)

    window_start = timestamps[-8 * 24 * 60]
    recent_grid = resample_to_grid(readings.loc[readings["ts"].ge(window_start)])
    recent_features = build_forecasting_features(recent_grid)
    comparison_times = full_grid.loc[
        full_grid["time"].ge(timestamps[-24 * 60] + pd.Timedelta(minutes=15)), "time"
    ]
    columns = [column for column in full_features.columns if column not in {"device_id", "time"}]
    full_rows = full_features.loc[
        full_features["time"].isin(comparison_times), columns
    ].reset_index(drop=True)
    recent_rows = recent_features.loc[
        recent_features["time"].isin(comparison_times), columns
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(full_rows, recent_rows)
