"""Leakage-safe forecasting features shared by training and inference."""

from __future__ import annotations

import math
from typing import Final

import pandas as pd

GRID_STEP: Final = pd.Timedelta(minutes=15)
LAGS: Final = (1, 2, 3, 4, 8, 12, 24, 48, 72, 96, 192, 672)
ROLLING_WINDOWS: Final = {"1h": 4, "6h": 24, "24h": 96}
TARGET_HORIZONS: Final = {"6h": 24, "24h": 96}
PROFILE_COLUMNS: Final = ("local_hour", "is_weekend", "expected_outflow_lph")


def _validate_grid(grid: pd.DataFrame) -> pd.DataFrame:
    required = {"device_id", "time", "level", "volume_l", "pump_frac", "valid_frac"}
    missing = required.difference(grid.columns)
    if missing:
        raise ValueError(f"grid missing required columns: {', '.join(sorted(missing))}")
    if grid.empty:
        raise ValueError("grid must contain at least one row")

    frame = grid.copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="raise")
    if frame["time"].isna().any():
        raise ValueError("grid timestamps cannot be null")
    if frame.duplicated(["device_id", "time"]).any():
        raise ValueError("grid timestamps must be unique per device")
    frame = frame.sort_values(["device_id", "time"], kind="stable").reset_index(drop=True)
    return frame


def _outflow_lph(frame: pd.DataFrame) -> pd.Series:
    volume_change = frame.groupby("device_id", sort=False)["volume_l"].diff()
    pump_off = frame["pump_frac"].eq(0)
    return (-volume_change * 4).clip(lower=0).where(pump_off)


def fit_consumption_profile(
    grid: pd.DataFrame,
    *,
    train_end: str | pd.Timestamp,
    train_start: str | pd.Timestamp | None = None,
    timezone: str = "Africa/Casablanca",
) -> pd.DataFrame:
    """Fit an hour/weekend expected-demand profile using training rows only."""
    frame = _validate_grid(grid)
    cutoff = pd.Timestamp(train_end)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    else:
        cutoff = cutoff.tz_convert("UTC")
    frame = frame.loc[frame["time"].le(cutoff)].copy()
    if frame.empty:
        raise ValueError("training profile requires grid rows at or before train_end")

    local_time = frame["time"].dt.tz_convert(timezone)
    frame["local_hour"] = local_time.dt.hour
    frame["is_weekend"] = local_time.dt.day_of_week.ge(5)
    frame["outflow_lph"] = _outflow_lph(frame)
    if train_start is not None:
        start = pd.Timestamp(train_start)
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        else:
            start = start.tz_convert("UTC")
        frame = frame.loc[frame["time"].ge(start + GRID_STEP)].copy()
        if frame.empty:
            raise ValueError(
                "training profile requires rows after train_start and at or before train_end"
            )
    global_rate = frame["outflow_lph"].median()
    if pd.isna(global_rate):
        global_rate = 0.0
    profile = (
        frame.groupby(["local_hour", "is_weekend"], observed=True)["outflow_lph"]
        .median()
        .rename("expected_outflow_lph")
        .reset_index()
    )
    full_index = pd.MultiIndex.from_product(
        [range(24), [False, True]], names=["local_hour", "is_weekend"]
    )
    profile = profile.set_index(["local_hour", "is_weekend"]).reindex(full_index)
    profile["expected_outflow_lph"] = profile["expected_outflow_lph"].fillna(global_rate)
    return profile.reset_index().loc[:, PROFILE_COLUMNS]


def _expected_demand(
    times: pd.Series,
    profile: pd.DataFrame,
    *,
    horizon_steps: int,
    timezone: str,
) -> pd.Series:
    rates = profile.set_index(["local_hour", "is_weekend"])["expected_outflow_lph"]
    expected_rates = pd.Series(0.0, index=times.index)
    for step in range(1, horizon_steps + 1):
        future_times = times + step * GRID_STEP
        local_times = future_times.dt.tz_convert(timezone)
        keys = pd.MultiIndex.from_arrays(
            [local_times.dt.hour, local_times.dt.day_of_week >= 5],
            names=["local_hour", "is_weekend"],
        )
        expected_rates += rates.reindex(keys).to_numpy()
    return expected_rates * 0.25


def build_forecasting_features(
    grid: pd.DataFrame,
    *,
    profile: pd.DataFrame | None = None,
    timezone: str = "Africa/Casablanca",
) -> pd.DataFrame:
    """Create backward-looking inputs and future targets on the 15-minute grid.

    The ``target_level_*`` columns are shifted forward and must never be passed
    as model inputs. Fit and persist ``profile`` using training data only.
    """
    frame = _validate_grid(grid)
    output = []

    for _, device in frame.groupby("device_id", sort=False):
        device = device.sort_values("time", kind="stable").copy()
        features = pd.DataFrame(index=device.index)
        features["device_id"] = device["device_id"]
        features["time"] = device["time"]
        features["level"] = device["level"]
        features["pump_frac_now"] = device["pump_frac"]

        levels = device["level"]
        for lag in LAGS:
            features[f"lag_{lag}"] = levels.shift(lag)
        for label, window in ROLLING_WINDOWS.items():
            rolling = levels.rolling(window=window, min_periods=1)
            features[f"level_mean_{label}"] = rolling.mean()
            features[f"level_std_{label}"] = rolling.std()
            features[f"level_min_{label}"] = rolling.min()
            features[f"level_max_{label}"] = rolling.max()

        for label, hours in (("1h", 1), ("3h", 3), ("6h", 6), ("24h", 24)):
            steps = hours * 4
            features[f"delta_{label}"] = levels - levels.shift(steps)
            features[f"net_rate_pph_{label}"] = (levels - levels.shift(steps)) / hours

        rates = _outflow_lph(device)
        features["outflow_lph"] = rates
        for label, window in ROLLING_WINDOWS.items():
            features[f"outflow_lph_{label}"] = rates.rolling(window=window, min_periods=1).mean()
        features["outflow_lph_7d"] = rates.rolling(window=672, min_periods=1).mean()
        features["max_hourly_outflow_24h"] = (
            features["outflow_lph_1h"].rolling(window=96, min_periods=1).max()
        )

        pump = device["pump_frac"]
        features["pump_frac_1h"] = pump.rolling(window=4, min_periods=1).mean()
        features["pump_frac_6h"] = pump.rolling(window=24, min_periods=1).mean()
        pump_step = pump.gt(0)
        step_number = pd.Series(range(len(device)), index=device.index, dtype="float64")
        last_pump_step = step_number.where(pump_step).ffill()
        features["steps_since_pump_on"] = step_number - last_pump_step
        features["rise_during_pump_6h"] = (levels - levels.shift(24)).where(
            pump_step.rolling(window=24, min_periods=1).max().gt(0)
        )
        features["pump_noflow_flag"] = (pump_step & (levels - levels.shift(1)).le(0)).astype("int8")

        local_time = device["time"].dt.tz_convert(timezone)
        hour = local_time.dt.hour + local_time.dt.minute / 60
        day = local_time.dt.day_of_week
        features["hour_sin"] = (2 * math.pi * hour / 24).map(math.sin)
        features["hour_cos"] = (2 * math.pi * hour / 24).map(math.cos)
        features["dow_sin"] = (2 * math.pi * day / 7).map(math.sin)
        features["dow_cos"] = (2 * math.pi * day / 7).map(math.cos)
        features["is_weekend"] = day.ge(5).astype("int8")
        features["valid_frac_1h"] = device["valid_frac"].rolling(window=4, min_periods=1).mean()

        if profile is not None:
            for horizon, steps in TARGET_HORIZONS.items():
                features[f"expected_outflow_next{horizon}_L"] = _expected_demand(
                    device["time"], profile, horizon_steps=steps, timezone=timezone
                )

        for horizon, steps in TARGET_HORIZONS.items():
            features[f"target_level_{horizon}"] = levels.shift(-steps)
        output.append(features)

    return (
        pd.concat(output).sort_values(["device_id", "time"], kind="stable").reset_index(drop=True)
    )
