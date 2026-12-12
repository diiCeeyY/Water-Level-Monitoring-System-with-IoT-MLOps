"""Anomaly detection features (PROJECT_GUIDE.md §14.2).

Extracts features per 15-minute grid step from raw telemetry and resampled grid:
  - Outflow dynamics: d_level_15m, d_level_1h, outflow_lph_1h, expected_outflow_lph,
    excess_outflow, min_outflow_6h, min_outflow_24h, night_outflow_lph
  - Sensor health: dist_std_1h, dist_nunique_1h, invalid_frac_1h, max_abs_step_1h
  - State & context: pump_frac_1h, level, hour_sin, hour_cos
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd

from wlm.features.forecasting import _outflow_lph, _validate_grid

GRID_STEP: Final = pd.Timedelta(minutes=15)
ANOMALY_FEATURE_COLS: Final = (
    "d_level_15m",
    "d_level_1h",
    "outflow_lph_1h",
    "expected_outflow_lph",
    "excess_outflow",
    "min_outflow_6h",
    "min_outflow_24h",
    "night_outflow_lph",
    "dist_std_1h",
    "dist_nunique_1h",
    "invalid_frac_1h",
    "max_abs_step_1h",
    "pump_frac_1h",
    "level",
    "hour_sin",
    "hour_cos",
)


def compute_raw_window_stats(
    raw: pd.DataFrame,
    grid_times: pd.Series | pd.DatetimeIndex,
    *,
    window: pd.Timedelta = pd.Timedelta(hours=1),
) -> pd.DataFrame:
    """Compute rolling 1-hour statistics directly from raw 1-minute measurements.

    For each timestamp t in grid_times, aggregates raw readings in (t - window, t]:
      - dist_std_1h: std of distance_cm (measures physical sensor noise)
      - dist_nunique_1h: count of distinct distance_cm readings
      - invalid_frac_1h: proportion of readings with sensor_ok == False or missing
      - max_abs_step_1h: maximum 1-minute distance jump in cm
    """
    frame = raw.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    frame = frame.sort_values("ts", kind="stable").reset_index(drop=True)

    records = []
    ts_series = frame["ts"]
    dist_array = (
        frame["distance_cm"].to_numpy(dtype=float)
        if "distance_cm" in frame.columns
        else np.full(len(frame), np.nan)
    )
    sensor_ok_array = (
        frame["sensor_ok"].fillna(False).to_numpy(dtype=bool)
        if "sensor_ok" in frame.columns
        else np.ones(len(frame), dtype=bool)
    )

    # Compute consecutive step differences
    step_diffs = np.abs(
        np.diff(dist_array, prepend=dist_array[0] if len(dist_array) > 0 else np.nan)
    )

    # Rule-only statistic. Keep the trained 16-column detector schema intact.
    minutes = ts_series.dt.floor("min").to_numpy(dtype="datetime64[m]")
    blocked_window = pd.Timedelta(minutes=30)
    for target_t in grid_times:
        t_utc = pd.Timestamp(target_t)
        if t_utc.tzinfo is None:
            t_utc = t_utc.tz_localize("UTC")
        else:
            t_utc = t_utc.tz_convert("UTC")

        t_start = t_utc - window

        idx_start = int(ts_series.searchsorted(t_start, side="right"))
        idx_end = int(ts_series.searchsorted(t_utc, side="right"))

        if idx_end > idx_start:
            window_dist = dist_array[idx_start:idx_end]
            window_ok = sensor_ok_array[idx_start:idx_end]
            window_diffs = step_diffs[idx_start:idx_end]

            valid_dist = window_dist[window_ok & ~np.isnan(window_dist)]
            std_val = float(np.std(valid_dist)) if len(valid_dist) > 1 else 0.0
            nunique_val = len(np.unique(valid_dist)) if len(valid_dist) > 0 else 0
            invalid_frac = 1.0 - (len(valid_dist) / max(len(window_dist), 60))
            max_step = (
                float(np.nanmax(window_diffs))
                if len(window_diffs) > 0 and not np.all(np.isnan(window_diffs))
                else 0.0
            )
        else:
            std_val = 0.0
            nunique_val = 0
            invalid_frac = 1.0
            max_step = 0.0

        short_start = int(ts_series.searchsorted(t_utc - blocked_window, side="right"))
        recent = dist_array[short_start:idx_end]
        valid = sensor_ok_array[short_start:idx_end] & np.isfinite(recent)
        recent = recent[valid]
        # At Wokwi's 5-second cadence, counts alone overstate temporal coverage.
        covered = len(np.unique(minutes[short_start:idx_end][valid])) >= 24
        short_std = float(np.std(recent)) if covered else np.nan

        records.append(
            {
                "time": t_utc,
                "dist_std_1h": std_val,
                "dist_std_30m": short_std,
                "frozen_30m": covered and np.ptp(recent) == 0,
                "dist_nunique_1h": nunique_val,
                "invalid_frac_1h": max(0.0, min(1.0, invalid_frac)),
                "max_abs_step_1h": max_step,
            }
        )

    return pd.DataFrame(records)


def build_anomaly_features(
    grid: pd.DataFrame,
    *,
    raw: pd.DataFrame | None = None,
    profile: pd.DataFrame | None = None,
    timezone: str = "Africa/Casablanca",
) -> pd.DataFrame:
    """Build the 16 anomaly features defined in PROJECT_GUIDE §14.2.

    Parameters
    ----------
    grid:     Resampled 15-minute grid DataFrame.
    raw:      Optional raw telemetry DataFrame to extract 1h noise stats.
              If omitted, synthetic noise metrics are estimated from grid.
    profile:  Consumption profile fitted on training data (local_hour x is_weekend).
    timezone: Local timezone for diurnal cycle calculations.

    Returns
    -------
    DataFrame with columns: ['device_id', 'time', *ANOMALY_FEATURE_COLS]
    """
    frame = _validate_grid(grid)
    output = []

    for device_id, device in frame.groupby("device_id", sort=False):
        device = device.sort_values("time", kind="stable").copy()
        features = pd.DataFrame(index=device.index)
        features["device_id"] = device["device_id"]
        features["time"] = device["time"]
        features["level"] = device["level"]

        # Level differences (15m and 1h = 4 steps)
        levels = device["level"]
        features["d_level_15m"] = levels - levels.shift(1)
        features["d_level_1h"] = levels - levels.shift(4)

        # Outflow rates
        rates = _outflow_lph(device)
        features["outflow_lph_1h"] = rates.rolling(window=4, min_periods=1).mean()
        features["min_outflow_6h"] = rates.rolling(window=24, min_periods=4).min()
        features["min_outflow_24h"] = rates.rolling(window=96, min_periods=16).min()

        # Local time components
        local_time = device["time"].dt.tz_convert(timezone)
        hour = local_time.dt.hour + local_time.dt.minute / 60
        day = local_time.dt.day_of_week
        is_weekend = day.ge(5)

        features["hour_sin"] = (2 * math.pi * hour / 24).map(math.sin)
        features["hour_cos"] = (2 * math.pi * hour / 24).map(math.cos)

        # Expected demand profile
        if profile is not None:
            profile_indexed = profile.set_index(["local_hour", "is_weekend"])[
                "expected_outflow_lph"
            ]
            keys = pd.MultiIndex.from_arrays(
                [local_time.dt.hour, is_weekend],
                names=["local_hour", "is_weekend"],
            )
            features["expected_outflow_lph"] = profile_indexed.reindex(keys).to_numpy()
        else:
            features["expected_outflow_lph"] = 0.0

        features["excess_outflow"] = features["outflow_lph_1h"] - features["expected_outflow_lph"]

        # Night outflow (00:00 - 05:00 local time)
        is_night = local_time.dt.hour.between(0, 5)
        night_rates = rates.where(is_night)
        features["night_outflow_lph"] = (
            night_rates.rolling(window=96, min_periods=1).mean().ffill().fillna(0.0)
        )

        # Pump fraction (1h = 4 steps)
        pump = device["pump_frac"]
        features["pump_frac_1h"] = pump.rolling(window=4, min_periods=1).mean()

        # Raw window noise statistics
        if raw is not None:
            raw_stats = compute_raw_window_stats(raw, device["time"])
            features["frozen_30m"] = raw_stats["frozen_30m"].values
            features["dist_std_30m"] = raw_stats["dist_std_30m"].values
            features["dist_std_1h"] = raw_stats["dist_std_1h"].values
            features["dist_nunique_1h"] = raw_stats["dist_nunique_1h"].values
            features["invalid_frac_1h"] = raw_stats["invalid_frac_1h"].values
            features["max_abs_step_1h"] = raw_stats["max_abs_step_1h"].values
        else:
            # Fallback estimation from grid
            features["dist_std_1h"] = (
                device["level"].rolling(window=4, min_periods=1).std().fillna(0.0) * 1.5
            )
            features["dist_nunique_1h"] = np.where(features["dist_std_1h"] > 0.05, 10, 1)
            features["invalid_frac_1h"] = 1.0 - device["valid_frac"].rolling(
                window=4, min_periods=1
            ).mean().fillna(1.0)
            features["max_abs_step_1h"] = (device["level"] - device["level"].shift(1)).abs().fillna(
                0.0
            ) * 1.5

        output.append(features)

    res = pd.concat(output).sort_values(["device_id", "time"], kind="stable").reset_index(drop=True)
    return res
