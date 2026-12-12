from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scripts.evaluate_relay_demand_challenger import (
    _infer_live_pump_state,
    _selection_cycle_id,
    build_training_demand_library,
    simulate_relay_paths,
)

from wlm.data.generator import generate_dataset_with_water_balance
from wlm.tank import load_tank_config

ROOT = Path(__file__).resolve().parents[2]


def _demand_history(days: int = 20) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2026-07-01T00:00:00Z",
        periods=days * 24 * 60,
        freq="min",
    )
    tank = load_tank_config()
    local_hours = timestamps.tz_convert("Africa/Casablanca").hour.to_numpy()
    hourly_draw = np.where((local_hours >= 7) & (local_hours <= 9), 0.55, 0.12)
    cumulative_draw = np.cumsum(hourly_draw / 60)
    volume = 900.0 - cumulative_draw
    return pd.DataFrame(
        {
            "device_id": tank.device_id,
            "ts": timestamps,
            "level_pct": volume / tank.capacity_l * 100,
            "volume_l": volume,
            "pump_on": False,
            "sensor_ok": True,
        }
    )


def test_training_demand_library_preserves_local_hour_shape_and_ignores_future_rows():
    history = _demand_history()
    train_start = "2026-07-01T00:00:00Z"
    train_end = "2026-07-19T00:00:00Z"
    tank = load_tank_config()
    library = build_training_demand_library(
        history,
        train_start=train_start,
        train_end_exclusive=train_end,
        nominal_flow_lpm=tank.nominal_flow_lpm,
    )
    changed_future = history.copy()
    changed_future.loc[changed_future["ts"] >= train_end, "volume_l"] = 1.0
    changed_future_library = build_training_demand_library(
        changed_future,
        train_start=train_start,
        train_end_exclusive=train_end,
        nominal_flow_lpm=tank.nominal_flow_lpm,
    )

    np.testing.assert_array_equal(
        library.hourly_profiles_l,
        changed_future_library.hourly_profiles_l,
    )
    assert library.metadata["training_profile_days"] >= 14
    assert library.hourly_profiles_l[:, 8].mean() > library.hourly_profiles_l[:, 2].mean()
    assert all(len(pairs) > 0 for pairs in library.eligible_pairs_by_weekday.values())


def test_relay_demand_simulator_matches_generator_for_observed_future_demand():
    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        params = yaml.safe_load(file)["generator"]
    params = {
        **params,
        "days": 2,
        "sensor_noise_sigma_cm": 0.0,
        "message_loss_fraction": 0.0,
        "network_gap_count": 0,
        "event_catalogue": {},
        "split": {"names": ["development"], "days": [2]},
    }
    tank = load_tank_config()
    _, _, trace = generate_dataset_with_water_balance(params, tank)
    issue_step = 10 * 60
    target_step = issue_step + 24 * 60
    issue = trace.iloc[issue_step]
    demand = trace["consumption_l"].iloc[issue_step:target_step].to_numpy(dtype=float)
    final_level = simulate_relay_paths(
        demand.reshape(1, 1, -1),
        initial_volume_l=np.asarray([issue["volume_before_l"]], dtype=float),
        pump_on_at_issue=np.asarray([issue["pump_on"]], dtype=bool),
        pump_age_minutes=np.asarray(
            [issue_step - issue["pump_started_step"] if issue["pump_on"] else 0],
            dtype=int,
        ),
        pump_start_level_pct=np.asarray([issue["pump_start_level_pct"]], dtype=float),
        lockout_remaining_minutes=np.asarray(
            [max(issue["lockout_until"] - issue_step, 0)],
            dtype=int,
        ),
        tank=tank,
    )
    expected_level = trace["volume_before_l"].iloc[target_step] / tank.capacity_l * 100

    np.testing.assert_allclose(final_level[0, 0], expected_level, atol=1e-10)


def test_issue_time_pump_state_does_not_read_future_telemetry():
    times = pd.date_range(
        "2026-10-01T12:00:00Z",
        periods=3,
        freq="min",
    )
    raw = pd.DataFrame(
        {
            "ts": times,
            "pump_on": [False, False, True],
            "level_pct": [50.0, 49.9, 35.0],
            "sensor_ok": [True, True, True],
        }
    )
    state = _infer_live_pump_state(
        raw,
        pd.DatetimeIndex(raw["ts"]),
        np.asarray([2], dtype=np.int64),
        np.asarray([], dtype=np.int64),
        times[1],
        load_tank_config(),
    )

    assert state is not None
    assert state["pump_on"] is False
    assert state["latest_pump_telemetry_time"] == times[1]
    assert (
        _selection_cycle_id(
            times[1],
            pd.DatetimeIndex(raw["ts"]),
            np.asarray([2], dtype=np.int64),
        )
        == "initial-cycle"
    )
