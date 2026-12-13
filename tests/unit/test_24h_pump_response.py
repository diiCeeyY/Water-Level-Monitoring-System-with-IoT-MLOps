import numpy as np
import pandas as pd
from scripts.evaluate_24h_pump_response import (
    add_pump_response_features,
    refill_proxy_labels,
)


def test_pump_response_features_reset_for_each_pump_run() -> None:
    times = pd.date_range("2026-01-01T00:00:00Z", periods=7, freq="15min")
    features = pd.DataFrame(
        {
            "device_id": ["tank-01"] * 7,
            "time": times,
            "level": [50.0, 49.0, 50.0, 53.0, 54.0, 52.0, 51.0],
            "pump_frac_now": [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )

    result = add_pump_response_features(features)

    np.testing.assert_allclose(
        result["pump_on_duration_h"],
        [0.0, 0.0, 0.25, 0.5, 0.0, 0.0, 0.25],
    )
    np.testing.assert_allclose(
        result["level_change_since_pump_on_pp"],
        [0.0, 0.0, 1.0, 4.0, 0.0, 0.0, -1.0],
    )


def test_refill_proxy_requires_a_rise_in_the_following_24_hours() -> None:
    times = pd.date_range("2026-01-01T00:00:00Z", periods=101, freq="15min")
    levels = np.full(len(times), 50.0)
    pumps = np.zeros(len(times))
    pumps[95] = 1.0
    levels[96] = 55.0
    levels[97] = 54.0
    grid = pd.DataFrame(
        {
            "device_id": ["tank-01"] * len(times),
            "time": times,
            "level": levels,
            "pump_frac": pumps,
        }
    )
    issue_times = pd.Series([times[0], times[1], times[96]])

    labels = refill_proxy_labels(grid, issue_times)

    np.testing.assert_array_equal(labels, [True, True, False])
