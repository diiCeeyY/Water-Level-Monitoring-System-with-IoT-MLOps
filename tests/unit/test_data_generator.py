import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from wlm.data.generate_regime_change import build_regime_change_dataset
from wlm.data.generator import _consumption, generate_dataset, generate_dataset_with_water_balance
from wlm.data.scenarios import allocate_events
from wlm.data.validate import save_validation_plots, validate_frames
from wlm.tank import load_tank_config

ROOT = Path(__file__).resolve().parents[2]


def _params():
    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return {**config["generator"], "split": config["split"]}


def test_scenario_allocator_covers_configured_counts_by_split():
    config = _params()
    params = config
    start = datetime(2026, 7, 1, tzinfo=timezone.utc)
    total_steps = params["days"] * 1440
    events = allocate_events(
        start=start,
        interval_seconds=60,
        total_steps=total_steps,
        split_days=params["split"]["days"],
        split_names=params["split"]["names"],
        catalogue=params["event_catalogue"],
        gap_hours=params["event_gap_hours"],
        rng=np.random.default_rng(params["seed"]),
    )
    counts = {
        (split, scenario): 0
        for split in params["split"]["names"]
        for scenario in params["event_catalogue"]
    }
    for event in events:
        counts[(event["split"], event["scenario"])] += 1
    for scenario, spec in params["event_catalogue"].items():
        for split, expected in zip(params["split"]["names"], spec["split_counts"], strict=True):
            assert counts[(split, scenario)] == expected


def test_generator_is_seeded_and_emits_schema_v1_rows():
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0
    tank = load_tank_config()

    measurements, events = generate_dataset(params, tank)
    repeat, repeat_events = generate_dataset(params, tank)

    pd.testing.assert_frame_equal(measurements, repeat)
    pd.testing.assert_frame_equal(events, repeat_events)
    assert len(measurements) == 2 * 1440
    assert measurements["source"].eq("synthetic").all()
    assert measurements["ts"].str.endswith("Z").all()
    assert events.empty
    pump = measurements["pump_on"].astype(bool)
    rising = pump & ~pump.shift(1, fill_value=False)
    falling = ~pump & pump.shift(1, fill_value=False)
    assert measurements.loc[rising, "level_pct"].le(35.5).all()
    assert measurements.loc[falling, "level_pct"].ge(89.5).all()
    validate_frames(measurements, events)


def test_water_balance_trace_matches_default_generation_and_conserves_volume():
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0
    tank = load_tank_config()

    measurements, events = generate_dataset(params, tank)
    traced_measurements, traced_events, water_balance = generate_dataset_with_water_balance(
        params,
        tank,
    )

    pd.testing.assert_frame_equal(measurements, traced_measurements)
    pd.testing.assert_frame_equal(events, traced_events)
    assert len(water_balance) == 2 * 1440
    unclipped_volume = (
        water_balance["volume_before_l"]
        + water_balance["pump_inflow_l"]
        - water_balance["consumption_l"]
        - water_balance["leak_l"]
    )
    expected_volume = np.clip(
        unclipped_volume,
        0,
        tank.capacity_l,
    )
    np.testing.assert_allclose(water_balance["volume_after_l"], expected_volume)
    np.testing.assert_allclose(
        water_balance["clipping_adjustment_l"],
        expected_volume - unclipped_volume,
    )


def test_paired_consumption_override_preserves_prefix_and_fixed_sensor_noise():
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0
    tank = load_tank_config()
    baseline, _, baseline_trace = generate_dataset_with_water_balance(params, tank)

    issue_step = 12 * 60
    stop_after_step = issue_step + 24 * 60 + 1
    alternate_demand = baseline_trace["consumption_l"].to_numpy(dtype=float, copy=True)
    alternate_demand[issue_step:] = 0
    paired, _, paired_trace = generate_dataset_with_water_balance(
        params,
        tank,
        consumption_override=alternate_demand,
        stop_after_step=stop_after_step,
    )

    pd.testing.assert_frame_equal(
        baseline.loc[baseline["seq"] < issue_step].reset_index(drop=True),
        paired.loc[paired["seq"] < issue_step].reset_index(drop=True),
    )
    np.testing.assert_array_equal(
        baseline_trace["sensor_noise_cm"].iloc[:stop_after_step],
        paired_trace["sensor_noise_cm"],
    )
    np.testing.assert_array_equal(
        paired_trace["consumption_l"],
        alternate_demand[:stop_after_step],
    )
    assert len(paired_trace) == stop_after_step
    assert paired_trace["volume_after_l"].iloc[-1] != baseline_trace["volume_after_l"].iloc[-1]


def test_paired_continuation_keeps_non_demand_randomness_fixed():
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0.01
    tank = load_tank_config()
    baseline, _, baseline_trace = generate_dataset_with_water_balance(params, tank)

    issue_step = 720
    stop_after_step = issue_step + 24 * 60 + 1
    alternate_demand = baseline_trace["consumption_l"].to_numpy(dtype=float, copy=True)
    alternate_demand[issue_step:] = 0
    paired, _, paired_trace = generate_dataset_with_water_balance(
        params,
        tank,
        consumption_override=alternate_demand,
        stop_after_step=stop_after_step,
    )

    baseline_prefix = baseline.loc[baseline["seq"] < issue_step].reset_index(drop=True)
    paired_prefix = paired.loc[paired["seq"] < issue_step].reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline_prefix, paired_prefix)
    np.testing.assert_array_equal(
        baseline_trace["sensor_noise_cm"].iloc[:stop_after_step],
        paired_trace["sensor_noise_cm"],
    )
    baseline_messages = set(baseline.loc[baseline["seq"] <= stop_after_step - 1, "seq"])
    paired_messages = set(paired["seq"])
    assert baseline_messages == paired_messages
    assert len(paired_trace) == stop_after_step


def test_event_parameters_are_valid_json():
    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "device_id": "tank-01",
                "start_time": "2026-07-01T00:00:00Z",
                "end_time": "2026-07-01T01:00:00Z",
                "event_type": "leak",
                "magnitude": 5.0,
                "params": json.dumps({"subtype": "slow", "flow_lph": 5.0}),
            }
        ]
    )
    measurements = pd.DataFrame(
        columns=[
            "schema_version",
            "device_id",
            "ts",
            "seq",
            "distance_cm",
            "level_pct",
            "volume_l",
            "pump_on",
            "sensor_ok",
            "rssi",
            "source",
        ]
    )
    # Event format is checked independently; valid empty measurement frames are accepted.
    validate_frames(measurements, events)


def test_seeded_consumption_has_daily_volume_and_peak_hours():
    demand = _consumption(
        start=datetime(2026, 7, 1, tzinfo=timezone.utc),
        steps=90 * 1440,
        interval_seconds=60,
        daily_mean_l=450,
        weekend_factor=1.15,
        day_sigma=0.15,
        draw_mean_l=8.8,
        rng=np.random.default_rng(20261112),
    )
    daily_totals = demand.reshape(90, 1440).sum(axis=1)
    assert 400 <= daily_totals.mean() <= 500
    by_hour = demand.reshape(90, 24, 60).mean(axis=(0, 2))
    assert by_hour[7:10].mean() > by_hour[0:6].mean()
    assert by_hour[18:21].mean() > by_hour[0:6].mean()


def test_regime_change_dataset_appends_repeatable_changed_consumption():
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0
    baseline, _ = generate_dataset(params, load_tank_config())
    config = {"generator": params}

    changed = build_regime_change_dataset(
        baseline,
        config,
        days=2,
        consumption_multiplier=1.5,
        morning_shift_hours=1.5,
        evening_peak_multiplier=1.3,
        night_usage_share=0.04,
    )
    repeat = build_regime_change_dataset(
        baseline,
        config,
        days=2,
        consumption_multiplier=1.5,
        morning_shift_hours=1.5,
        evening_peak_multiplier=1.3,
        night_usage_share=0.04,
    )

    pd.testing.assert_frame_equal(changed, repeat)
    pd.testing.assert_frame_equal(changed.iloc[: len(baseline)].reset_index(drop=True), baseline)
    changed_times = pd.to_datetime(changed["ts"], utc=True)
    assert changed_times.is_monotonic_increasing
    assert changed_times.is_unique
    assert changed["seq"].is_monotonic_increasing
    assert changed.iloc[len(baseline) :]["source"].eq("synthetic").all()


def test_scenario_only_can_start_after_existing_data():
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0
    baseline, _ = generate_dataset(params, load_tank_config())

    scenario = build_regime_change_dataset(
        baseline,
        {"generator": params},
        days=2,
        scenario_start_time="2026-07-04T00:00:00Z",
        initial_level_pct=43.5,
        initial_seq=2100,
        scenario_only=True,
    )

    assert len(scenario) == 2 * 1440
    assert scenario["ts"].iloc[0] == "2026-07-04T00:00:00Z"
    assert scenario["seq"].iloc[0] == 2100
    assert scenario["ts"].is_monotonic_increasing


def test_validation_plots_are_written(tmp_path):
    params = _params()
    params["days"] = 2
    params["split"] = {"names": ["train", "validation", "test"], "days": [1, 1, 0]}
    params["event_catalogue"] = {}
    params["network_gap_count"] = 0
    params["message_loss_fraction"] = 0
    measurements, events = generate_dataset(params, load_tank_config())

    save_validation_plots(measurements, events, tmp_path)

    assert {path.name for path in tmp_path.glob("*.png")} == {
        "daily_profile.png",
        "level_with_events.png",
        "refill_timing.png",
    }
