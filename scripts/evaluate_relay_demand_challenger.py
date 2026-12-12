"""Evaluate a training-history demand-path ensemble with frozen relay logic."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.baselines import PersistenceBaseline, SeasonalNaiveBaseline
from wlm.models.bundle import ForecastBundle
from wlm.tank import TankConfig, load_tank_config

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "reports" / "success" / "24_relay_demand_challenger_protocol_20261210.json"
OUTPUT_PATH = ROOT / "reports" / "success" / "25_relay_demand_challenger_results_20261210.json"
HISTORICAL_PATH = ROOT / "data" / "raw" / "historical_90d.parquet"
INCUMBENT_DIR = ROOT / "models" / "serving_cache" / "wlm-forecast-24h"
PARAMS_PATH = ROOT / "params.yaml"
TANK_PATH = ROOT / "config" / "tank.yaml"
TIMEZONE = "Africa/Casablanca"
HORIZON_HOURS = 24
MINUTES_PER_HOUR = 60
HORIZON_MINUTES = HORIZON_HOURS * MINUTES_PER_HOUR
LOW_LEVEL_LIMIT = 40.0
TRAINING_MAX_DEMAND_LPH = 200.0
TRAINING_WINSOR_QUANTILE = 0.995
ORIGIN_BATCH_SIZE = 24


@dataclass(frozen=True)
class DemandLibrary:
    hourly_profiles_l: np.ndarray
    dates: tuple[date, ...]
    profile_index_by_date: dict[date, int]
    eligible_pairs_by_weekday: dict[int, np.ndarray]
    metadata: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def build_training_demand_library(
    historical: pd.DataFrame,
    *,
    train_start: str,
    train_end_exclusive: str,
    nominal_flow_lpm: float,
) -> DemandLibrary:
    hourly = resample_to_grid(historical, freq="1h", source_interval="1min")
    hourly = hourly.sort_values(["device_id", "time"], kind="stable").reset_index(drop=True)
    if hourly["device_id"].nunique() != 1:
        raise ValueError("The demand-path library requires exactly one training device.")
    hourly["time"] = pd.to_datetime(hourly["time"], utc=True, errors="raise")
    start = _utc_timestamp(train_start)
    end = _utc_timestamp(train_end_exclusive)
    selected = hourly["time"].ge(start) & hourly["time"].lt(end)
    frame = hourly.loc[selected].copy().reset_index(drop=True)
    if frame.empty:
        raise ValueError("The frozen demand training window contains no hourly telemetry.")

    volume_delta = frame["volume_l"].diff()
    time_delta = frame["time"].diff()
    usable_measurements = (
        frame["valid_frac"].ge(0.8)
        & frame["valid_frac"].shift(1).ge(0.8)
        & time_delta.eq(pd.Timedelta(hours=1))
        & volume_delta.notna()
    )
    nominal_inflow = nominal_flow_lpm * MINUTES_PER_HOUR * frame["pump_frac"]
    estimated_draw = nominal_inflow - volume_delta
    pump_off = frame["pump_frac"].eq(0)
    plausible_pump_on = (
        frame["pump_frac"].gt(0)
        & volume_delta.gt(0)
        & estimated_draw.ge(0)
        & estimated_draw.le(TRAINING_MAX_DEMAND_LPH)
    )
    usable_draw = usable_measurements & (pump_off | plausible_pump_on)
    draw = estimated_draw.where(usable_draw).clip(lower=0)
    usable_draw_values = draw.dropna()
    if usable_draw_values.empty:
        raise ValueError("No plausible training demand bins could be estimated.")
    winsor_limit = float(usable_draw_values.quantile(TRAINING_WINSOR_QUANTILE))
    draw = draw.clip(upper=winsor_limit)

    local_times = pd.DatetimeIndex(frame["time"]).tz_convert(TIMEZONE)
    frame["local_date"] = [value.date() for value in local_times]
    frame["local_hour"] = local_times.hour
    frame["weekday"] = local_times.dayofweek
    frame["is_weekend"] = local_times.dayofweek >= 5
    frame["draw_l"] = draw.to_numpy(dtype=float)

    observed = frame.loc[frame["draw_l"].notna()]
    weekday_hour = observed.groupby(["weekday", "local_hour"])["draw_l"].median()
    weekend_hour = observed.groupby(["is_weekend", "local_hour"])["draw_l"].median()
    hour_median = observed.groupby("local_hour")["draw_l"].median()
    global_median = float(observed["draw_l"].median())

    def impute(row: pd.Series) -> float:
        value = row["draw_l"]
        if pd.notna(value):
            return float(value)
        key = (int(row["weekday"]), int(row["local_hour"]))
        if key in weekday_hour.index:
            return float(weekday_hour.loc[key])
        weekend_key = (bool(row["is_weekend"]), int(row["local_hour"]))
        if weekend_key in weekend_hour.index:
            return float(weekend_hour.loc[weekend_key])
        return float(hour_median.get(int(row["local_hour"]), global_median))

    imputed_bins = int(frame["draw_l"].isna().sum())
    frame["draw_l"] = frame.apply(impute, axis=1)
    daily_profiles = []
    profile_dates = []
    for local_date, group in frame.groupby("local_date", sort=True):
        if group["local_hour"].nunique() != 24 or len(group) != 24:
            continue
        profile = (
            group.groupby("local_hour")["draw_l"].median().reindex(range(24)).to_numpy(dtype=float)
        )
        if not np.isfinite(profile).all() or (profile < 0).any():
            raise ValueError(f"Training demand profile for {local_date} is invalid.")
        daily_profiles.append(profile)
        profile_dates.append(local_date)
    if len(daily_profiles) < 14:
        raise ValueError("At least two complete training weeks are required for path sampling.")

    date_index = {value: index for index, value in enumerate(profile_dates)}
    by_weekday: dict[int, list[tuple[int, int]]] = {weekday: [] for weekday in range(7)}
    for profile_date, index in date_index.items():
        following_date = profile_date + timedelta(days=1)
        following_index = date_index.get(following_date)
        if following_index is not None:
            by_weekday[profile_date.weekday()].append((index, following_index))
    pairs = {
        weekday: np.asarray(values, dtype=np.int64).reshape(-1, 2)
        for weekday, values in by_weekday.items()
    }
    if any(values.size == 0 for values in pairs.values()):
        raise ValueError(
            "Training data does not contain complete adjacent profiles for each weekday."
        )

    daily_totals = np.asarray(daily_profiles, dtype=float).sum(axis=1)
    metadata = {
        "window_start": start.isoformat(),
        "window_end_exclusive": end.isoformat(),
        "source_hourly_rows": int(len(frame)),
        "usable_draw_bins": int(usable_draw.sum()),
        "pump_off_draw_bins": int((usable_measurements & pump_off).sum()),
        "plausible_pump_on_draw_bins": int((usable_measurements & plausible_pump_on).sum()),
        "imputed_bins": imputed_bins,
        "training_profile_days": len(daily_profiles),
        "profiles_per_weekday": {
            str(weekday): int(len(values)) for weekday, values in pairs.items()
        },
        "winsor_limit_lph": winsor_limit,
        "daily_profile_total_l_quantiles": {
            str(quantile): float(np.quantile(daily_totals, quantile))
            for quantile in (0.1, 0.5, 0.9)
        },
    }
    return DemandLibrary(
        hourly_profiles_l=np.asarray(daily_profiles, dtype=float),
        dates=tuple(profile_dates),
        profile_index_by_date=date_index,
        eligible_pairs_by_weekday=pairs,
        metadata=metadata,
    )


def _demand_paths_for_times(
    issue_times: pd.DatetimeIndex,
    library: DemandLibrary,
) -> tuple[np.ndarray, int]:
    if len(issue_times) == 0:
        raise ValueError("At least one issue time is required.")
    local_issue_times = issue_times.tz_convert(TIMEZONE)
    weekdays = np.unique(local_issue_times.dayofweek)
    if len(weekdays) != 1:
        raise ValueError("Path batches must contain issue times from one local weekday.")
    pairs = library.eligible_pairs_by_weekday[int(weekdays[0])]
    path_count = len(pairs)
    paths = np.empty((len(issue_times), path_count, HORIZON_MINUTES), dtype=float)
    profiles = library.hourly_profiles_l
    for origin_index, issue_time in enumerate(issue_times):
        local_times = pd.date_range(
            start=issue_time,
            periods=HORIZON_MINUTES,
            freq="min",
        ).tz_convert(TIMEZONE)
        origin_date = local_times[0].date()
        day_offsets = np.fromiter(
            ((local_date - origin_date).days for local_date in local_times.date),
            dtype=np.int64,
            count=HORIZON_MINUTES,
        )
        if day_offsets.min() < 0 or day_offsets.max() > 1:
            raise ValueError("A 24-hour local path needs more than two adjacent training profiles.")
        profile_indices = pairs[:, day_offsets]
        hour_indices = local_times.hour.to_numpy(dtype=np.int64)
        paths[origin_index] = profiles[profile_indices, hour_indices[None, :]] / MINUTES_PER_HOUR
    return paths, path_count


def simulate_relay_paths(
    demand_paths_l_per_minute: np.ndarray,
    *,
    initial_volume_l: np.ndarray,
    pump_on_at_issue: np.ndarray,
    pump_age_minutes: np.ndarray,
    pump_start_level_pct: np.ndarray,
    lockout_remaining_minutes: np.ndarray,
    tank: TankConfig,
) -> np.ndarray:
    """Return final physical levels for issue-aligned demand paths."""
    if demand_paths_l_per_minute.ndim != 3:
        raise ValueError("demand paths must have shape (origins, paths, minutes)")
    origins, paths, horizon = demand_paths_l_per_minute.shape
    if horizon != HORIZON_MINUTES:
        raise ValueError(f"demand paths must contain exactly {HORIZON_MINUTES} minutes")
    state_vectors = (
        initial_volume_l,
        pump_on_at_issue,
        pump_age_minutes,
        pump_start_level_pct,
        lockout_remaining_minutes,
    )
    if any(vector.shape != (origins,) for vector in state_vectors):
        raise ValueError("each issue-time simulator state must align with the origin dimension")
    if not np.isfinite(demand_paths_l_per_minute).all() or (demand_paths_l_per_minute < 0).any():
        raise ValueError("demand paths must contain finite non-negative draws")

    volume = np.broadcast_to(initial_volume_l[:, None], (origins, paths)).copy()
    pump_on = np.broadcast_to(pump_on_at_issue[:, None], (origins, paths)).copy()
    pump_age = np.broadcast_to(pump_age_minutes[:, None], (origins, paths)).astype(np.int64)
    pump_start_level = np.broadcast_to(
        pump_start_level_pct[:, None],
        (origins, paths),
    ).astype(float)
    lockout = np.broadcast_to(
        lockout_remaining_minutes[:, None],
        (origins, paths),
    ).astype(np.int64)
    dry_run_steps = int(np.ceil(tank.dry_run_timeout_minutes))
    retry_steps = int(np.ceil(tank.retry_after_dry_run_minutes))

    for minute in range(horizon):
        inflow_l = pump_on.astype(float) * tank.nominal_flow_lpm
        volume = np.clip(
            volume + inflow_l - demand_paths_l_per_minute[:, :, minute],
            0.0,
            tank.capacity_l,
        )
        if minute + 1 == horizon:
            break
        true_level_pct = volume / tank.capacity_l * 100
        distance = np.round(
            tank.distance_empty_cm - tank.usable_height_cm * true_level_pct / 100,
            1,
        )
        measured_level_pct = np.clip(
            (tank.distance_empty_cm - distance) / tank.usable_height_cm * 100,
            0.0,
            100.0,
        )

        was_on = pump_on.copy()
        age_next = np.where(was_on, pump_age + 1, 0)
        lockout_next = np.where(was_on, lockout, np.maximum(lockout - 1, 0))
        stop_at_high_level = was_on & (measured_level_pct >= tank.pump_off_at_or_above_pct)
        stop_dry_run = (
            was_on
            & ~stop_at_high_level
            & (age_next >= dry_run_steps)
            & (measured_level_pct < pump_start_level + tank.dry_run_min_rise_pct)
        )
        start_pump = (
            ~was_on & (lockout_next == 0) & (measured_level_pct <= tank.pump_on_at_or_below_pct)
        )
        pump_on = (was_on & ~(stop_at_high_level | stop_dry_run)) | start_pump
        pump_age = np.where(start_pump, 0, np.where(pump_on, age_next, 0))
        pump_start_level = np.where(start_pump, measured_level_pct, pump_start_level)
        lockout = np.where(
            stop_dry_run,
            retry_steps,
            np.where(start_pump, 0, lockout_next),
        )

    return volume / tank.capacity_l * 100


def _infer_live_pump_state(
    raw: pd.DataFrame,
    raw_times: pd.DatetimeIndex,
    pump_transition_starts: np.ndarray,
    pump_transition_stops: np.ndarray,
    issue_time: pd.Timestamp,
    tank: TankConfig,
) -> dict[str, Any] | None:
    issue_position = int(raw_times.searchsorted(issue_time, side="right") - 1)
    if issue_position < 0:
        return None
    latest = raw.iloc[issue_position]
    age = issue_time - raw_times[issue_position]
    if age > pd.Timedelta(minutes=15) or pd.isna(latest["pump_on"]):
        return None

    pump_on = bool(latest["pump_on"])
    pump_age = 0
    pump_start_level = 0.0
    pump_start_time = None
    lockout_remaining = 0
    if pump_on:
        starts = pump_transition_starts[pump_transition_starts <= issue_position]
        if not len(starts):
            return None
        start_position = int(starts[-1])
        start_row = raw.iloc[start_position]
        start_level = pd.to_numeric(start_row["level_pct"], errors="coerce")
        if pd.isna(start_level):
            return None
        pump_start_time = raw_times[start_position]
        pump_age = max(
            0,
            int((issue_time - pump_start_time).total_seconds() // 60),
        )
        pump_start_level = float(start_level)
        if pump_age > 24 * MINUTES_PER_HOUR:
            return None
    else:
        stops = pump_transition_stops[pump_transition_stops <= issue_position]
        if len(stops):
            stop_position = int(stops[-1])
            previous_starts = pump_transition_starts[pump_transition_starts < stop_position]
            if len(previous_starts):
                start_position = int(previous_starts[-1])
                start_row = raw.iloc[start_position]
                stop_row = raw.iloc[stop_position]
                start_level = pd.to_numeric(start_row["level_pct"], errors="coerce")
                stop_level = pd.to_numeric(stop_row["level_pct"], errors="coerce")
                elapsed = raw_times[stop_position] - raw_times[start_position]
                start_sensor_ok = bool(start_row["sensor_ok"])
                stop_sensor_ok = bool(stop_row["sensor_ok"])
                dry_run_duration = pd.Timedelta(minutes=tank.dry_run_timeout_minutes)
                if (
                    start_sensor_ok
                    and stop_sensor_ok
                    and pd.notna(start_level)
                    and pd.notna(stop_level)
                    and elapsed >= dry_run_duration
                    and stop_level < start_level + tank.dry_run_min_rise_pct
                ):
                    lockout_until = raw_times[stop_position] + pd.Timedelta(
                        minutes=tank.retry_after_dry_run_minutes
                    )
                    lockout_remaining = max(
                        0,
                        int((lockout_until - issue_time).total_seconds() // 60),
                    )

    return {
        "pump_on": pump_on,
        "pump_age_minutes": pump_age,
        "pump_start_level_pct": pump_start_level,
        "lockout_remaining_minutes": lockout_remaining,
        "latest_pump_telemetry_time": raw_times[issue_position],
        "pump_start_time": pump_start_time,
    }


def _selection_cycle_id(
    issue_time: pd.Timestamp,
    raw_times: pd.DatetimeIndex,
    transition_starts: np.ndarray,
) -> str:
    position = int(raw_times.searchsorted(issue_time, side="right") - 1)
    starts = transition_starts[transition_starts <= position]
    return f"cycle-{len(starts):02d}" if len(starts) else "initial-cycle"


def _simulate_origin_group(
    issue_times: pd.DatetimeIndex,
    states: pd.DataFrame,
    library: DemandLibrary,
    tank: TankConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_levels = np.empty(len(issue_times), dtype=float)
    median_levels = np.empty(len(issue_times), dtype=float)
    path_counts = np.empty(len(issue_times), dtype=int)
    local_weekdays = issue_times.tz_convert(TIMEZONE).dayofweek.to_numpy()
    for weekday in np.unique(local_weekdays):
        group_positions = np.flatnonzero(local_weekdays == weekday)
        for offset in range(0, len(group_positions), ORIGIN_BATCH_SIZE):
            positions = group_positions[offset : offset + ORIGIN_BATCH_SIZE]
            group_times = issue_times.take(positions)
            demand_paths, path_count = _demand_paths_for_times(group_times, library)
            group_states = states.iloc[positions]
            final_levels = simulate_relay_paths(
                demand_paths,
                initial_volume_l=group_states["initial_volume_l"].to_numpy(dtype=float),
                pump_on_at_issue=group_states["pump_on"].to_numpy(dtype=bool),
                pump_age_minutes=group_states["pump_age_minutes"].to_numpy(dtype=int),
                pump_start_level_pct=group_states["pump_start_level_pct"].to_numpy(dtype=float),
                lockout_remaining_minutes=group_states["lockout_remaining_minutes"].to_numpy(
                    dtype=int
                ),
                tank=tank,
            )
            mean_levels[positions] = final_levels.mean(axis=1)
            median_levels[positions] = np.median(final_levels, axis=1)
            path_counts[positions] = path_count
    return mean_levels, median_levels, path_counts


def metric_summary(
    targets: np.ndarray,
    predictions: np.ndarray,
    current_levels: np.ndarray,
) -> dict[str, Any]:
    valid = np.isfinite(targets) & np.isfinite(predictions)
    if not valid.any():
        raise ValueError("No finite target/prediction pairs are available.")
    errors = predictions[valid] - targets[valid]
    low_level = valid & np.isfinite(current_levels) & (current_levels < LOW_LEVEL_LIMIT)
    return {
        "n": int(valid.sum()),
        "mae_pp": float(np.mean(np.abs(errors))),
        "signed_bias_pp": float(np.mean(errors)),
        "low_level_n": int(low_level.sum()),
        "low_level_mae_pp": (
            float(np.mean(np.abs(predictions[low_level] - targets[low_level])))
            if low_level.any()
            else None
        ),
    }


def _scenario_params(
    config: dict[str, Any],
    historical: pd.DataFrame,
    *,
    seed: int,
    days: int,
    start_time: str,
) -> dict[str, Any]:
    params = dict(config["generator"])
    params.update(
        {
            "seed": seed,
            "days": days,
            "start_time": start_time,
            "event_catalogue": {},
            "split": {"names": ["development"], "days": [days]},
        }
    )
    valid = historical.loc[
        historical["sensor_ok"].fillna(False).astype(bool)
        & pd.to_numeric(historical["level_pct"], errors="coerce").between(0, 100)
    ]
    if valid.empty:
        raise ValueError("Historical baseline has no valid initial level.")
    params["initial_level_pct"] = float(valid.iloc[-1]["level_pct"])
    return params


def _generate_scenario(
    params: dict[str, Any],
    tank: TankConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    measurements, events = generate_dataset(params, tank)
    if not events.empty:
        raise ValueError("Development scenario unexpectedly contains injected events.")
    measurements["ts"] = pd.to_datetime(measurements["ts"], utc=True, errors="raise")
    canonical = measurements.assign(
        ts=measurements["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ).sort_values(["device_id", "ts"], kind="stable")
    csv = canonical.to_csv(index=False, lineterminator="\n")
    metadata = {
        "seed": int(params["seed"]),
        "start_time": _utc_timestamp(str(params["start_time"])).isoformat(),
        "days": int(params["days"]),
        "initial_level_pct": float(params["initial_level_pct"]),
        "measurement_rows": len(measurements),
        "events": len(events),
        "measurements_sha256": hashlib.sha256(csv.encode("utf-8")).hexdigest(),
    }
    return measurements, metadata


def _prepare_forecast_inputs(
    historical: pd.DataFrame,
    scenario: pd.DataFrame,
    bundle: ForecastBundle,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    combined_raw = pd.concat([historical, scenario], ignore_index=True)
    combined_raw["ts"] = pd.to_datetime(combined_raw["ts"], utc=True, errors="raise")
    if combined_raw["ts"].duplicated().any():
        raise ValueError("Historical and generated scenario timestamps overlap.")
    grid = resample_to_grid(combined_raw)
    grid["time"] = pd.to_datetime(grid["time"], utc=True, errors="raise")
    features = build_forecasting_features(grid, profile=bundle.profile)
    raw = combined_raw.sort_values(["device_id", "ts"], kind="stable").reset_index(drop=True)
    return raw, grid, features


def _make_origin_states(
    features: pd.DataFrame,
    grid: pd.DataFrame,
    raw: pd.DataFrame,
    issue_times: pd.DatetimeIndex,
    tank: TankConfig,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    raw_times = pd.DatetimeIndex(raw["ts"])
    pump = raw["pump_on"].fillna(False).to_numpy(dtype=bool)
    transitions = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
    stops = np.flatnonzero(~pump & np.r_[False, pump[:-1]])
    grid_by_time = grid.set_index("time")
    features_by_time = features.set_index("time")
    rows = []
    excluded = []
    for issue_time in issue_times:
        if issue_time not in features_by_time.index or issue_time not in grid_by_time.index:
            excluded.append(
                {
                    "issue_time": issue_time.isoformat(),
                    "reason": "missing issue-time grid row",
                }
            )
            continue
        feature_row = features_by_time.loc[issue_time]
        grid_row = grid_by_time.loc[issue_time]
        current_level = pd.to_numeric(feature_row["level"], errors="coerce")
        current_volume = pd.to_numeric(grid_row["volume_l"], errors="coerce")
        if not np.isfinite(current_level) or not np.isfinite(current_volume):
            excluded.append(
                {"issue_time": issue_time.isoformat(), "reason": "missing observed level"}
            )
            continue
        live_pump = _infer_live_pump_state(
            raw,
            raw_times,
            transitions,
            stops,
            issue_time,
            tank,
        )
        if live_pump is None:
            excluded.append(
                {
                    "issue_time": issue_time.isoformat(),
                    "reason": "pump state/start unavailable from telemetry",
                }
            )
            continue
        rows.append(
            {
                "time": issue_time,
                "level_pct": float(current_level),
                "initial_volume_l": float(current_volume),
                **live_pump,
            }
        )
    return pd.DataFrame(rows), excluded


def _prepare_scenario(
    historical: pd.DataFrame,
    config: dict[str, Any],
    tank: TankConfig,
    bundle: ForecastBundle,
    *,
    seed: int,
    days: int,
    start_time: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    params = _scenario_params(
        config,
        historical,
        seed=seed,
        days=days,
        start_time=start_time,
    )
    scenario, metadata = _generate_scenario(params, tank)
    raw, grid, features = _prepare_forecast_inputs(historical, scenario, bundle)
    return raw, grid, features, metadata


def _selection_results(
    *,
    protocol: dict[str, Any],
    historical: pd.DataFrame,
    config: dict[str, Any],
    tank: TankConfig,
    bundle: ForecastBundle,
    library: DemandLibrary,
) -> tuple[str, dict[str, Any]]:
    selection = protocol["point_summary_selection"]
    raw, grid, features, scenario_metadata = _prepare_scenario(
        historical,
        config,
        tank,
        bundle,
        seed=int(selection["selection_scenario_seed"]),
        days=int(selection["days"]),
        start_time=str(selection["start_time"]),
    )
    issue_times = pd.DatetimeIndex([_utc_timestamp(value) for value in selection["issue_times"]])
    states, excluded = _make_origin_states(features, grid, raw, issue_times, tank)
    if excluded or len(states) != len(issue_times):
        raise ValueError(f"Frozen point-summary selection origins are unavailable: {excluded}")
    path_mean, path_median, path_count = _simulate_origin_group(
        pd.DatetimeIndex(states["time"]),
        states,
        library,
        tank,
    )
    feature_rows = features.set_index("time").loc[states["time"]]
    targets = feature_rows["target_level_24h"].to_numpy(dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError("A frozen selection origin has no exact 24-hour target.")

    raw_times = pd.DatetimeIndex(raw["ts"])
    pump = raw["pump_on"].fillna(False).to_numpy(dtype=bool)
    transitions = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
    cycle_ids = [_selection_cycle_id(time, raw_times, transitions) for time in states["time"]]
    state_rows = []
    for index, row in states.reset_index(drop=True).iterrows():
        state_rows.append(
            {
                "issue_time": row["time"].isoformat(),
                "cycle_id": cycle_ids[index],
                "demand_path_count": int(path_count[index]),
                "observed_target_pct": float(targets[index]),
                "path_mean_pct": float(path_mean[index]),
                "path_median_pct": float(path_median[index]),
                "path_mean_absolute_error_pp": float(abs(path_mean[index] - targets[index])),
                "path_median_absolute_error_pp": float(abs(path_median[index] - targets[index])),
            }
        )
    selection_frame = pd.DataFrame(state_rows)
    by_cycle = (
        selection_frame.groupby("cycle_id", sort=True)
        .agg(
            mean_mae_pp=("path_mean_absolute_error_pp", "mean"),
            median_mae_pp=("path_median_absolute_error_pp", "mean"),
            origins=("issue_time", "size"),
        )
        .reset_index()
    )
    mean_cycle_mae = float(by_cycle["mean_mae_pp"].mean())
    median_cycle_mae = float(by_cycle["median_mae_pp"].mean())
    if abs(mean_cycle_mae - median_cycle_mae) <= 1e-9:
        selected_summary = "median"
    else:
        selected_summary = "mean" if mean_cycle_mae < median_cycle_mae else "median"
    return selected_summary, {
        "scenario": scenario_metadata,
        "selection_origins": state_rows,
        "cycle_weighted_mae": {
            "mean_summary_pp": mean_cycle_mae,
            "median_summary_pp": median_cycle_mae,
            "cycle_count": int(len(by_cycle)),
            "cycle_breakdown": by_cycle.to_dict(orient="records"),
        },
        "selected_point_summary": selected_summary,
        "excluded_issue_times": excluded,
    }


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite challenger results {OUTPUT_PATH}.")
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    if protocol["status"] != "frozen_before_selection_and_evaluation":
        raise ValueError("The relay-demand challenger protocol is not frozen.")
    if sha256_file(HISTORICAL_PATH) != protocol["training"]["data_sha256"]:
        raise ValueError("Historical demand training data differs from the frozen protocol.")
    if sha256_file(INCUMBENT_DIR / "model.joblib") != protocol["incumbent"]["artifact_sha256"]:
        raise ValueError("Incumbent model hash differs from the frozen protocol.")

    bundle = ForecastBundle.load(INCUMBENT_DIR)
    if (
        bundle.model_name != protocol["incumbent"]["model_name"]
        or bundle.horizon != "24h"
        or bundle.feature_set_hash != protocol["incumbent"]["feature_set_sha256_prefix"]
        or len(bundle.feature_cols) != protocol["incumbent"]["feature_count"]
    ):
        raise ValueError("The serving-cache bundle differs from the frozen incumbent.")

    historical = pd.read_parquet(HISTORICAL_PATH)
    config = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    tank = load_tank_config(TANK_PATH)
    library = build_training_demand_library(
        historical,
        train_start=protocol["training"]["window_start"],
        train_end_exclusive=protocol["training"]["window_end_exclusive"],
        nominal_flow_lpm=tank.nominal_flow_lpm,
    )
    selected_summary, selection_report = _selection_results(
        protocol=protocol,
        historical=historical,
        config=config,
        tank=tank,
        bundle=bundle,
        library=library,
    )

    evaluation = protocol["evaluation"]
    raw, grid, features, scenario_metadata = _prepare_scenario(
        historical,
        config,
        tank,
        bundle,
        seed=int(evaluation["scenario_seed"]),
        days=int(evaluation["days"]),
        start_time=str(evaluation["start_time"]),
    )
    bundle_predictions = bundle.predict(features)
    persistence = PersistenceBaseline().predict(features)
    seasonal_naive = SeasonalNaiveBaseline(horizon_h=24).predict(features)
    fold_results = []
    excluded_results = []
    for fold in evaluation["issue_time_folds"]:
        start = _utc_timestamp(fold["start"])
        end = _utc_timestamp(fold["end_exclusive"])
        fold_mask = (
            features["time"].ge(start)
            & features["time"].lt(end)
            & features["target_level_24h"].notna()
        )
        fold_features = features.loc[fold_mask].copy()
        issue_times = pd.DatetimeIndex(fold_features["time"])
        states, excluded = _make_origin_states(features, grid, raw, issue_times, tank)
        excluded_results.extend({"fold": int(fold["fold"]), **item} for item in excluded)
        if states.empty:
            raise ValueError(f"Evaluation fold {fold['fold']} has no viable forecast origins.")

        mean_levels, median_levels, path_counts = _simulate_origin_group(
            pd.DatetimeIndex(states["time"]),
            states,
            library,
            tank,
        )
        challenger_predictions = mean_levels if selected_summary == "mean" else median_levels
        feature_positions = pd.Series(
            np.arange(len(features), dtype=np.int64),
            index=pd.DatetimeIndex(features["time"]),
        )
        selected_positions = feature_positions.loc[pd.DatetimeIndex(states["time"])].to_numpy(
            dtype=np.int64
        )
        targets = features.loc[selected_positions, "target_level_24h"].to_numpy(dtype=float)
        current_levels = features.loc[selected_positions, "level"].to_numpy(dtype=float)
        model_predictions = bundle_predictions[selected_positions]
        persistence_predictions = persistence[selected_positions]
        seasonal_predictions = seasonal_naive[selected_positions]
        metrics = {
            "incumbent": metric_summary(targets, model_predictions, current_levels),
            "relay_demand_challenger": metric_summary(
                targets,
                challenger_predictions,
                current_levels,
            ),
            "persistence": metric_summary(targets, persistence_predictions, current_levels),
            "seasonal_naive_24h": metric_summary(
                targets,
                seasonal_predictions,
                current_levels,
            ),
        }
        best_naive_name = min(
            ("persistence", "seasonal_naive_24h"),
            key=lambda name: metrics[name]["mae_pp"],
        )
        challenger_metrics = metrics["relay_demand_challenger"]
        gates = {
            "bias_within_3pp": abs(challenger_metrics["signed_bias_pp"]) <= 3.0,
            "mae_below_best_naive": (
                challenger_metrics["mae_pp"] < metrics[best_naive_name]["mae_pp"]
            ),
            "mae_below_incumbent": (challenger_metrics["mae_pp"] < metrics["incumbent"]["mae_pp"]),
        }
        gates["all_pass"] = all(gates.values())
        fold_results.append(
            {
                "fold": int(fold["fold"]),
                "start": start.isoformat(),
                "end_exclusive": end.isoformat(),
                "forecast_origins": int(len(states)),
                "excluded_target_origins": int(len(excluded)),
                "path_count_min": int(path_counts.min()),
                "path_count_mean": float(path_counts.mean()),
                "path_count_max": int(path_counts.max()),
                "models": metrics,
                "best_naive_model": best_naive_name,
                "acceptance_gates": gates,
            }
        )

    all_folds_pass = all(result["acceptance_gates"]["all_pass"] for result in fold_results)
    report = {
        "schema_version": 1,
        "experiment_type": "development_only_24h_relay_demand_challenger",
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "purpose": (
            "Compare a training-history demand-path ensemble and known relay simulator "
            "with the frozen incumbent and naive baselines on fresh synthetic cycles."
        ),
        "candidate_trained": False,
        "incumbent_changed": False,
        "production_model_changed": False,
        "warning_benchmark_changed": False,
        "sealed_data_access": False,
        "mlflow_logging_enabled": False,
        "selected_point_summary": selected_summary,
        "selection": selection_report,
        "training_demand_library": library.metadata,
        "evaluation_scenario": scenario_metadata,
        "evaluation": {
            "scenario_seed": int(evaluation["scenario_seed"]),
            "issue_time_folds": fold_results,
            "excluded_origins": excluded_results,
            "common_origin_policy": (
                "Score incumbent, challenger, and naive baselines on the same origins with "
                "a valid target, current level/volume, and observable pump state."
            ),
            "interval_calibration": "None; no prediction interval or coverage claim is made.",
        },
        "decision": {
            "all_folds_pass": all_folds_pass,
            "challenger_advance": all_folds_pass,
            "production_change": False,
            "warning_benchmark_changed": False,
            "recommendation": (
                "All predeclared fold-level criteria pass; the challenger remains development-only "
                "and requires separate review before any production change."
                if all_folds_pass
                else (
                    "The challenger fails one or more predeclared fold-level criteria. "
                    "Keep the incumbent and warning benchmark unchanged."
                )
            ),
        },
        "source_hashes": {
            "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
            "historical_data_sha256": sha256_file(HISTORICAL_PATH),
            "incumbent_model_sha256": sha256_file(INCUMBENT_DIR / "model.joblib"),
            "forecasting_features_source_sha256": sha256_file(
                ROOT / "src" / "wlm" / "features" / "forecasting.py"
            ),
            "grid_source_sha256": sha256_file(ROOT / "src" / "wlm" / "features" / "grid.py"),
            "generator_source_sha256": sha256_file(ROOT / "src" / "wlm" / "data" / "generator.py"),
            "tank_config_sha256": sha256_file(TANK_PATH),
            "challenger_script_sha256": sha256_file(Path(__file__).resolve()),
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
                "selected_point_summary": selected_summary,
                "selection": selection_report["cycle_weighted_mae"],
                "folds": fold_results,
                "all_folds_pass": all_folds_pass,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
