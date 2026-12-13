import numpy as np
import pandas as pd
import pytest

from wlm.data.generator import generate_dataset_with_water_balance
from wlm.tank import load_tank_config


def params():
    return dict(
        seed=7,
        start_time="2040-01-01T00:00:00Z",
        days=1,
        interval_seconds=60,
        split=dict(names=["train", "validation", "test"], days=[1, 0, 0]),
        event_catalogue={},
        event_gap_hours=0,
        daily_consumption_l=435,
        weekend_factor=1.15,
        consumption_day_sigma=0.15,
        draw_mean_l=8.8,
        message_loss_fraction=0,
        network_gap_count=0,
        network_gap_min_minutes=3,
        network_gap_max_minutes=12,
        initial_level_pct=80,
        sensor_noise_sigma_cm=0.3,
    )


def test_constant_schedule_preserves_simulator():
    tank = load_tank_config()
    a = generate_dataset_with_water_balance(params(), tank)
    b = generate_dataset_with_water_balance(params(), tank, pump_start_schedule=np.full(1440, 35))
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x, y)


@pytest.mark.parametrize(
    "schedule", [np.zeros(2), np.full(1440, np.nan), np.full(1440, 90), np.full(1440, -1)]
)
def test_invalid_schedule_rejected(schedule):
    with pytest.raises(ValueError, match="pump_start_schedule"):
        generate_dataset_with_water_balance(
            params(), load_tank_config(), pump_start_schedule=schedule
        )


def test_future_schedule_does_not_change_past():
    schedule = np.full(1440, 35.0)
    a = generate_dataset_with_water_balance(
        params(), load_tank_config(), pump_start_schedule=schedule
    )[2]
    schedule[720:] = 80
    b = generate_dataset_with_water_balance(
        params(), load_tank_config(), pump_start_schedule=schedule
    )[2]
    pd.testing.assert_frame_equal(a.iloc[:720], b.iloc[:720])
