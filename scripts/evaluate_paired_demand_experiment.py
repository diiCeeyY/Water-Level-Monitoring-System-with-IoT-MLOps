"""Compare a frozen forecast with paired simulated demand continuations."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from wlm.data.generator import _consumption, generate_dataset_with_water_balance
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.tank import TankConfig, load_tank_config

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "reports" / "success" / "22_development_paired_demand_protocol_20261210.json"
OUTPUT_PATH = ROOT / "reports" / "success" / "23_development_paired_demand_experiment_20261210.json"
HISTORICAL_PATH = ROOT / "data" / "raw" / "historical_90d.parquet"
INCUMBENT_DIR = ROOT / "models" / "serving_cache" / "wlm-forecast-24h"
PARAMS_PATH = ROOT / "params.yaml"
TANK_PATH = ROOT / "config" / "tank.yaml"
HORIZON_HOURS = 24
STEPS_PER_HOUR = 60
HORIZON_STEPS = HORIZON_HOURS * STEPS_PER_HOUR
GRID_STEP = pd.Timedelta(minutes=15)
RECENT_HISTORY = pd.Timedelta(hours=24)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def demand_for_seed(
    params: dict[str, Any],
    start: datetime,
    steps: int,
    seed: int,
) -> np.ndarray:
    return _consumption(
        start=start,
        steps=steps,
        interval_seconds=int(params["interval_seconds"]),
        daily_mean_l=float(params["daily_consumption_l"]),
        weekend_factor=float(params["weekend_factor"]),
        day_sigma=float(params["consumption_day_sigma"]),
        draw_mean_l=float(params["draw_mean_l"]),
        rng=np.random.default_rng(seed),
        daily_consumption_multiplier=float(params.get("daily_consumption_multiplier", 1.0)),
        morning_peak_shift_hours=float(params.get("morning_peak_shift_hours", 0.0)),
        evening_peak_multiplier=float(params.get("evening_peak_multiplier", 1.0)),
        night_usage_share=float(params.get("night_usage_share", 0.0)),
    )


def make_scenario_params(
    protocol: dict[str, Any],
    historical: pd.DataFrame,
) -> tuple[dict[str, Any], datetime]:
    config = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    params = dict(config["generator"])
    scenario = protocol["scenario"]
    params.update(
        {
            "seed": int(scenario["base_seed"]),
            "start_time": scenario["start_time"],
            "days": int(scenario["days"]),
            "event_catalogue": {},
            "split": {
                "names": ["evaluation"],
                "days": [int(scenario["days"])],
            },
        }
    )
    valid = historical.loc[
        historical["sensor_ok"].fillna(False).astype(bool)
        & pd.to_numeric(historical["level_pct"], errors="coerce").between(0, 100)
    ]
    if valid.empty:
        raise ValueError("The frozen historical baseline has no valid initial level.")
    params["initial_level_pct"] = float(valid.iloc[-1]["level_pct"])
    start = pd.Timestamp(scenario["start_time"]).to_pydatetime()
    if int(params["interval_seconds"]) != 60:
        raise ValueError("This paired experiment requires the frozen one-minute simulator step.")
    return params, start


def pump_cycle_ids(water_balance: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    pump = water_balance["pump_on"].to_numpy(dtype=bool)
    starts = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
    identifiers = np.zeros(len(pump), dtype=np.int64)
    for cycle_number, start in enumerate(starts, start=1):
        next_start = starts[cycle_number] if cycle_number < len(starts) else len(pump)
        identifiers[start:next_start] = cycle_number
    return identifiers, [int(value) for value in starts]


def feature_history_snapshot(
    grid: pd.DataFrame,
    features: pd.DataFrame,
    feature_cols: list[str],
    issue_time: pd.Timestamp,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    issue_row = features.loc[features["time"].eq(issue_time)]
    if len(issue_row) != 1:
        raise ValueError(f"Expected one feature row at fixed issue time {issue_time}.")
    feature_values = {name: json_value(issue_row.iloc[0][name]) for name in feature_cols}
    grid_history = grid.loc[
        grid["time"].ge(issue_time - RECENT_HISTORY) & grid["time"].le(issue_time)
    ]
    history = [
        {
            name: json_value(row[name])
            for name in (
                "time",
                "level",
                "volume_l",
                "pump_frac",
                "valid_count",
                "message_count",
                "valid_frac",
            )
        }
        for _, row in grid_history.iterrows()
    ]
    return feature_values, history


def observed_endpoint_level(
    measurements: pd.DataFrame,
    target_step: int,
) -> tuple[float, int]:
    window = measurements.loc[
        measurements["seq"].gt(target_step - 15)
        & measurements["seq"].le(target_step)
        & measurements["sensor_ok"].fillna(False).astype(bool)
    ]
    levels = pd.to_numeric(window["level_pct"], errors="coerce")
    levels = levels.loc[levels.between(0, 100)]
    if levels.empty:
        raise ValueError(
            f"No valid sensor readings in the 15-minute bin ending at step {target_step}."
        )
    return float(levels.median()), int(len(levels))


def first_refill_timing(
    water_balance: pd.DataFrame,
    issue_step: int,
    target_step: int,
) -> dict[str, Any]:
    pump = water_balance["pump_on"].iloc[issue_step:target_step].to_numpy(dtype=bool)
    active_at_issue = bool(pump[0])
    if active_at_issue:
        start = 0
    else:
        starts = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
        if not len(starts):
            return {
                "pump_active_at_issue": False,
                "first_refill_start_hours": None,
                "first_refill_duration_hours": None,
            }
        start = int(starts[0])
    off = np.flatnonzero(~pump[start + 1 :])
    end = int(start + 1 + off[0]) if len(off) else len(pump)
    return {
        "pump_active_at_issue": active_at_issue,
        "first_refill_start_hours": float(start / STEPS_PER_HOUR),
        "first_refill_duration_hours": float((end - start) / STEPS_PER_HOUR),
    }


def verify_paired_randomness(
    base_measurements: pd.DataFrame,
    base_trace: pd.DataFrame,
    branch_measurements: pd.DataFrame,
    branch_trace: pd.DataFrame,
    *,
    issue_step: int,
    stop_after_step: int,
) -> None:
    pre_issue_columns = [
        "volume_before_l",
        "pump_on",
        "pump_started_step",
        "pump_start_level_pct",
        "lockout_until",
        "measured_distance_cm",
        "measured_level_pct",
        "consumption_l",
    ]
    pd.testing.assert_frame_equal(
        base_trace.loc[: issue_step - 1, pre_issue_columns].reset_index(drop=True),
        branch_trace.loc[: issue_step - 1, pre_issue_columns].reset_index(drop=True),
    )
    issue_state_columns = [column for column in pre_issue_columns if column != "consumption_l"]
    pd.testing.assert_frame_equal(
        base_trace.loc[[issue_step], issue_state_columns].reset_index(drop=True),
        branch_trace.loc[[issue_step], issue_state_columns].reset_index(drop=True),
    )
    np.testing.assert_array_equal(
        base_trace["sensor_noise_cm"].iloc[:stop_after_step].to_numpy(),
        branch_trace["sensor_noise_cm"].to_numpy(),
    )
    base_rows = (
        base_measurements.loc[base_measurements["seq"].lt(stop_after_step), ["seq", "rssi"]]
        .sort_values("seq")
        .reset_index(drop=True)
    )
    branch_rows = (
        branch_measurements.loc[:, ["seq", "rssi"]].sort_values("seq").reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(base_rows, branch_rows)


def summarize_state(
    *,
    protocol: dict[str, Any],
    params: dict[str, Any],
    start: datetime,
    tank: TankConfig,
    base_measurements: pd.DataFrame,
    base_trace: pd.DataFrame,
    cycle_ids: np.ndarray,
    cycle_starts: list[int],
    features: pd.DataFrame,
    grid: pd.DataFrame,
    bundle: ForecastBundle,
    issue_time: pd.Timestamp,
) -> tuple[dict[str, Any] | None, str | None]:
    scenario = protocol["scenario"]
    issue_step_float = (issue_time - pd.Timestamp(scenario["start_time"])).total_seconds() / 60
    issue_step = int(issue_step_float)
    if issue_step_float != issue_step:
        raise ValueError(f"Fixed issue time {issue_time} is not on a one-minute boundary.")
    target_step = issue_step + HORIZON_STEPS
    if target_step >= len(base_trace):
        return None, "24-hour target extends beyond the base scenario."

    issue_features = features.loc[features["time"].eq(issue_time)]
    if len(issue_features) != 1:
        return None, "No unique feature row at the fixed issue time."
    if pd.isna(issue_features.iloc[0]["target_level_24h"]):
        return None, "The baseline has no observed 24-hour target at this fixed time."
    try:
        baseline_target, _ = observed_endpoint_level(base_measurements, target_step)
    except ValueError as error:
        return None, str(error)
    if not np.isclose(
        baseline_target,
        float(issue_features.iloc[0]["target_level_24h"]),
        atol=1e-10,
    ):
        raise ValueError("Baseline endpoint bin differs from the incumbent's exact 24-hour target.")

    prediction = float(bundle.predict(issue_features)[0])
    feature_values, recent_history = feature_history_snapshot(
        grid,
        features,
        bundle.feature_cols,
        issue_time,
    )
    feature_bytes = json.dumps(
        feature_values,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    state = base_trace.iloc[issue_step]
    current_cycle = int(cycle_ids[issue_step])
    cycle_id = f"cycle-{current_cycle:02d}" if current_cycle else "initial-cycle"
    cycle_start_step = cycle_starts[current_cycle - 1] if current_cycle else None
    state_record = {
        "issue_time": issue_time.isoformat(),
        "cycle_id": cycle_id,
        "issue_step": issue_step,
        "target_step": target_step,
        "incumbent_prediction_pct": prediction,
        "baseline_target_level_pct": baseline_target,
        "feature_vector_sha256": hashlib.sha256(feature_bytes).hexdigest(),
        "feature_values": feature_values,
        "recent_history_15min_grid": recent_history,
        "simulator_state_before_issue_interval": {
            "true_volume_l": float(state["volume_before_l"]),
            "true_level_pct": float(state["true_level_pct_before"]),
            "pump_on": bool(state["pump_on"]),
            "pump_started_step": int(state["pump_started_step"]),
            "pump_start_level_pct": float(state["pump_start_level_pct"]),
            "lockout_until_step": int(state["lockout_until"]),
            "previous_distance_cm": float(state["previous_distance_cm"]),
            "measured_distance_cm": float(state["measured_distance_cm"]),
            "measured_level_pct": float(state["measured_level_pct"]),
            "sensor_noise_cm": float(state["sensor_noise_cm"]),
            "last_pump_cycle_start_step": cycle_start_step,
        },
        "replicates": [],
    }
    baseline_consumption = base_trace["consumption_l"].to_numpy(dtype=float)
    steps = len(base_trace)
    outcome_levels = []
    true_levels = []
    for demand_seed in protocol["paired_continuations"]["demand_seeds"]:
        alternate_demand = demand_for_seed(params, start, steps, int(demand_seed))
        demand_override = baseline_consumption.copy()
        demand_override[issue_step:target_step] = alternate_demand[issue_step:target_step]
        demand_hash = hashlib.sha256(
            demand_override[issue_step:target_step].astype("<f8", copy=False).tobytes()
        ).hexdigest()
        stop_after_step = target_step + 1
        branch_measurements, branch_events, branch_trace = generate_dataset_with_water_balance(
            params,
            tank,
            consumption_override=demand_override,
            stop_after_step=stop_after_step,
        )
        if not branch_events.empty:
            raise ValueError("A paired branch unexpectedly contains injected events.")
        verify_paired_randomness(
            base_measurements,
            base_trace,
            branch_measurements,
            branch_trace,
            issue_step=issue_step,
            stop_after_step=stop_after_step,
        )
        final_level, endpoint_count = observed_endpoint_level(
            branch_measurements,
            target_step,
        )
        final_true_level = float(
            branch_trace.iloc[target_step]["volume_before_l"] / tank.capacity_l * 100
        )
        segment = branch_trace.iloc[issue_step:target_step]
        timing = first_refill_timing(branch_trace, issue_step, target_step)
        outcome_levels.append(final_level)
        true_levels.append(final_true_level)
        state_record["replicates"].append(
            {
                "demand_seed": int(demand_seed),
                "future_demand_sha256": demand_hash,
                "total_consumption_l": float(segment["consumption_l"].sum()),
                "total_pump_inflow_l": float(segment["pump_inflow_l"].sum()),
                "total_leak_l": float(segment["leak_l"].sum()),
                "endpoint_measurement_count": endpoint_count,
                "simulated_final_observed_level_pct": final_level,
                "simulated_final_true_level_pct": final_true_level,
                **timing,
            }
        )

    levels = np.asarray(outcome_levels, dtype=float)
    true_level_values = np.asarray(true_levels, dtype=float)
    refill_start_hours = [
        replicate["first_refill_start_hours"]
        for replicate in state_record["replicates"]
        if replicate["first_refill_start_hours"] is not None
    ]
    state_record["summary"] = {
        "continuation_count": int(len(levels)),
        "simulated_mean_final_level_pct": float(levels.mean()),
        "prediction_minus_simulated_mean_pp": float(prediction - levels.mean()),
        "simulated_sample_sd_pp": float(levels.std(ddof=1)),
        "simulated_p10_level_pct": float(np.quantile(levels, 0.10)),
        "simulated_p90_level_pct": float(np.quantile(levels, 0.90)),
        "simulated_min_level_pct": float(levels.min()),
        "simulated_max_level_pct": float(levels.max()),
        "simulated_mean_final_true_level_pct": float(true_level_values.mean()),
        "mean_consumption_l": float(
            np.mean([replicate["total_consumption_l"] for replicate in state_record["replicates"]])
        ),
        "mean_pump_inflow_l": float(
            np.mean([replicate["total_pump_inflow_l"] for replicate in state_record["replicates"]])
        ),
        "first_refill_started_count": len(refill_start_hours),
        "mean_first_refill_start_hours": (
            float(np.mean(refill_start_hours)) if refill_start_hours else None
        ),
    }
    return state_record, None


def cycle_summary(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for state in states:
        grouped.setdefault(state["cycle_id"], []).append(state)
    for cycle_id, cycle_states in grouped.items():
        summaries = [state["summary"] for state in cycle_states]
        predictions = [state["incumbent_prediction_pct"] for state in cycle_states]
        simulated_means = [summary["simulated_mean_final_level_pct"] for summary in summaries]
        results.append(
            {
                "cycle_id": cycle_id,
                "starting_state_count": len(cycle_states),
                "continuations_per_state": summaries[0]["continuation_count"],
                "issue_times": [state["issue_time"] for state in cycle_states],
                "mean_incumbent_prediction_pct": float(np.mean(predictions)),
                "mean_simulated_final_level_pct": float(np.mean(simulated_means)),
                "prediction_minus_simulated_mean_pp": float(
                    np.mean(predictions) - np.mean(simulated_means)
                ),
                "mean_within_state_simulated_sd_pp": float(
                    np.mean([summary["simulated_sample_sd_pp"] for summary in summaries])
                ),
                "mean_within_state_p10_level_pct": float(
                    np.mean([summary["simulated_p10_level_pct"] for summary in summaries])
                ),
                "mean_within_state_p90_level_pct": float(
                    np.mean([summary["simulated_p90_level_pct"] for summary in summaries])
                ),
                "mean_simulated_consumption_l": float(
                    np.mean([summary["mean_consumption_l"] for summary in summaries])
                ),
                "mean_simulated_pump_inflow_l": float(
                    np.mean([summary["mean_pump_inflow_l"] for summary in summaries])
                ),
                "first_refill_started_count": int(
                    sum(summary["first_refill_started_count"] for summary in summaries)
                ),
                "continuation_count": int(
                    sum(summary["continuation_count"] for summary in summaries)
                ),
                "mean_first_refill_start_hours": (
                    float(
                        np.mean(
                            [
                                summary["mean_first_refill_start_hours"]
                                for summary in summaries
                                if summary["mean_first_refill_start_hours"] is not None
                            ]
                        )
                    )
                    if any(
                        summary["mean_first_refill_start_hours"] is not None
                        for summary in summaries
                    )
                    else None
                ),
            }
        )
    return results


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite experiment report {OUTPUT_PATH}.")
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    if protocol["status"] != "frozen_before_simulation":
        raise ValueError("The paired-demand protocol is not frozen.")
    expected_history_hash = "931b173244c5db02f51dfc0670956d0e07285b0aa7e09f7745001bb7100aa688"
    if sha256_file(HISTORICAL_PATH) != expected_history_hash:
        raise ValueError("Historical baseline differs from the frozen source data.")
    if sha256_file(INCUMBENT_DIR / "model.joblib") != protocol["incumbent"]["artifact_sha256"]:
        raise ValueError("Incumbent model hash differs from the frozen protocol.")

    bundle = ForecastBundle.load(INCUMBENT_DIR)
    if (
        bundle.model_name != protocol["incumbent"]["model_name"]
        or bundle.horizon != "24h"
        or bundle.feature_set_hash != protocol["incumbent"]["feature_set_sha256_prefix"]
        or len(bundle.feature_cols) != protocol["incumbent"]["feature_count"]
    ):
        raise ValueError("Serving-cache bundle differs from the frozen incumbent.")

    historical = pd.read_parquet(HISTORICAL_PATH)
    params, start = make_scenario_params(protocol, historical)
    tank = load_tank_config(TANK_PATH)
    base_measurements, events, base_trace = generate_dataset_with_water_balance(params, tank)
    if not events.empty:
        raise ValueError("The fresh paired-demand base scenario contains injected events.")
    base_measurements["ts"] = pd.to_datetime(base_measurements["ts"], utc=True, errors="raise")
    base_trace["time"] = pd.to_datetime(base_trace["time"], utc=True, errors="raise")
    canonical = base_measurements.assign(
        ts=base_measurements["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ).sort_values(["device_id", "ts"], kind="stable")
    measurement_csv = canonical.to_csv(index=False, lineterminator="\n")
    scenario_metadata = {
        "seed": int(protocol["scenario"]["base_seed"]),
        "start_time": start.isoformat(),
        "days": int(protocol["scenario"]["days"]),
        "initial_level_pct": float(params["initial_level_pct"]),
        "measurement_rows": len(base_measurements),
        "events": len(events),
        "measurements_sha256": hashlib.sha256(measurement_csv.encode("utf-8")).hexdigest(),
    }

    combined_raw = pd.concat([historical, base_measurements], ignore_index=True)
    combined_raw["ts"] = pd.to_datetime(combined_raw["ts"], utc=True, errors="raise")
    if combined_raw["ts"].duplicated().any():
        raise ValueError("Historical baseline and fresh paired scenario overlap.")
    grid = resample_to_grid(combined_raw)
    features = build_forecasting_features(grid, profile=bundle.profile)
    cycle_ids, cycle_starts = pump_cycle_ids(base_trace)

    states = []
    exclusions = []
    for fixed_time in protocol["starting_states"]["issue_times"]:
        issue_time = pd.Timestamp(fixed_time).tz_convert("UTC")
        state, reason = summarize_state(
            protocol=protocol,
            params=params,
            start=start,
            tank=tank,
            base_measurements=base_measurements,
            base_trace=base_trace,
            cycle_ids=cycle_ids,
            cycle_starts=cycle_starts,
            features=features,
            grid=grid,
            bundle=bundle,
            issue_time=issue_time,
        )
        if state is None:
            exclusions.append({"issue_time": issue_time.isoformat(), "reason": reason})
        else:
            states.append(state)
    distinct_cycles = {state["cycle_id"] for state in states}
    if len(states) != len(protocol["starting_states"]["issue_times"]):
        raise ValueError(
            "At least one frozen issue time was excluded; no replacement was authorized."
        )
    if len(distinct_cycles) < 4:
        raise ValueError("The frozen issue times did not cover at least four pump cycles.")

    unclipped = (
        base_trace["volume_before_l"]
        + base_trace["pump_inflow_l"]
        - base_trace["consumption_l"]
        - base_trace["leak_l"]
    )
    expected_after = np.clip(unclipped, 0, tank.capacity_l)
    if not np.allclose(base_trace["volume_after_l"], expected_after, rtol=0, atol=1e-9):
        raise ValueError("Base-scenario water balance did not reconcile.")

    report = {
        "schema_version": 1,
        "experiment_type": "development_only_paired_demand_continuations",
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "purpose": (
            "Compare frozen incumbent predictions with paired future-demand outcomes "
            "from saved simulator states; not model validation or a production decision."
        ),
        "candidate_trained": False,
        "incumbent_changed": False,
        "warning_benchmark_changed": False,
        "sealed_data_access": False,
        "mlflow_logging_enabled": False,
        "scenario": scenario_metadata,
        "controls": {
            "varied": "Future consumption random draws only, starting at each issue-time interval.",
            "fixed": (
                "Base simulator seed, all baseline demand before issue time, pump relay logic, "
                "pump availability, tank configuration, sensor-noise stream, message-loss and "
                "network-gap stream, and all other simulator parameters."
            ),
            "verified_per_branch": [
                "Simulator state and consumption are identical through the issue time.",
                "Sensor-noise values are identical through the 24-hour endpoint.",
                "Message sequence and RSSI values are identical through the endpoint.",
            ],
            "continuations_per_state": int(
                protocol["paired_continuations"]["replicates_per_state"]
            ),
            "horizon_hours": HORIZON_HOURS,
            "fixed_issue_times": protocol["starting_states"]["issue_times"],
            "excluded_issue_times": exclusions,
            "cycle_definition": (
                "Group each fixed issue time by the most recent pump-on transition at or before "
                "that time in the base scenario; initial-cycle means no such transition yet."
            ),
        },
        "base_water_balance": {
            "steps": int(len(base_trace)),
            "pump_cycles": len(cycle_starts),
            "total_consumption_l": float(base_trace["consumption_l"].sum()),
            "total_pump_inflow_l": float(base_trace["pump_inflow_l"].sum()),
            "total_leak_l": float(base_trace["leak_l"].sum()),
            "max_abs_volume_residual_l": float(
                np.max(np.abs(base_trace["volume_after_l"] - expected_after))
            ),
        },
        "starting_states": states,
        "cycle_table": cycle_summary(states),
        "interpretation_limits": [
            "Paired continuations are conditional on each saved synthetic starting state.",
            (
                "Cycle rows summarize fixed starting states; overlapping 15-minute forecast "
                "origins are not sampled as independent outcomes."
            ),
            (
                "A wide continuation spread supports uncertainty analysis but does not satisfy "
                "the point-bias criterion."
            ),
            "The experiment does not change the incumbent, warning benchmark, or sealed result.",
        ],
        "source_hashes": {
            "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
            "historical_data_sha256": sha256_file(HISTORICAL_PATH),
            "incumbent_model_sha256": sha256_file(INCUMBENT_DIR / "model.joblib"),
            "generator_source_sha256": sha256_file(ROOT / "src" / "wlm" / "data" / "generator.py"),
            "diagnostic_script_sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "scenario": scenario_metadata,
                "fixed_issue_times": len(states),
                "distinct_cycles": len(distinct_cycles),
                "cycle_table": report["cycle_table"],
                "base_water_balance": report["base_water_balance"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
