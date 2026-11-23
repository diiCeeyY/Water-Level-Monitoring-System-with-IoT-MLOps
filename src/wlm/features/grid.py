"""Resample raw telemetry onto the shared right-edge forecasting grid."""

from __future__ import annotations

import pandas as pd

GRID_COLUMNS = (
    "device_id",
    "time",
    "level",
    "volume_l",
    "pump_frac",
    "valid_count",
    "message_count",
    "valid_frac",
)


def resample_to_grid(
    measurements: pd.DataFrame,
    *,
    freq: str = "15min",
    source_interval: str = "1min",
) -> pd.DataFrame:
    """Build a right-edge grid from raw telemetry, using medians of valid readings.

    A grid row at time ``t`` summarizes raw readings in ``(t - freq, t]``.
    """
    required = {"device_id", "ts", "level_pct", "volume_l", "pump_on", "sensor_ok"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"measurements missing required columns: {', '.join(sorted(missing))}")
    if measurements.empty:
        return pd.DataFrame(columns=GRID_COLUMNS)

    frequency = pd.Timedelta(freq)
    source_step = pd.Timedelta(source_interval)
    if frequency <= pd.Timedelta(0) or source_step <= pd.Timedelta(0):
        raise ValueError("freq and source_interval must be positive durations")
    expected_count, remainder = divmod(frequency.value, source_step.value)
    if remainder or expected_count < 1:
        raise ValueError("freq must be an integer multiple of source_interval")

    frame = measurements.loc[:, sorted(required)].copy()
    frame["time"] = pd.to_datetime(frame.pop("ts"), utc=True, errors="raise")
    if frame["time"].isna().any():
        raise ValueError("measurement timestamps cannot be null")
    if frame.duplicated(["device_id", "time"]).any():
        raise ValueError("measurement timestamps must be unique per device")

    frame["level_pct"] = pd.to_numeric(frame["level_pct"], errors="coerce")
    frame["volume_l"] = pd.to_numeric(frame["volume_l"], errors="coerce")
    frame["sensor_ok"] = frame["sensor_ok"].fillna(False).astype(bool)
    frame["pump_on"] = frame["pump_on"].fillna(False).astype(bool)
    valid = frame["sensor_ok"] & frame["level_pct"].between(0, 100) & frame["volume_l"].notna()
    frame["valid_level"] = frame["level_pct"].where(valid)
    frame["valid_volume_l"] = frame["volume_l"].where(valid)
    frame["valid_count"] = valid.astype("int64")
    frame["message_count"] = 1
    frame["pump_frac"] = frame["pump_on"].astype(float)

    results = []
    for device_id, device_frame in frame.groupby("device_id", sort=True):
        device_frame = device_frame.set_index("time").sort_index()
        grouped = device_frame.resample(freq, closed="right", label="right", origin="start_day")
        grid = grouped.agg(
            level=("valid_level", "median"),
            volume_l=("valid_volume_l", "median"),
            pump_frac=("pump_frac", "mean"),
            valid_count=("valid_count", "sum"),
            message_count=("message_count", "sum"),
        )
        grid["valid_count"] = grid["valid_count"].fillna(0).astype("int64")
        grid["message_count"] = grid["message_count"].fillna(0).astype("int64")
        grid["valid_frac"] = (grid["valid_count"] / expected_count).clip(upper=1.0)
        grid["device_id"] = device_id
        grid = grid.reset_index(names="time")
        results.append(grid.loc[:, GRID_COLUMNS])

    return (
        pd.concat(results, ignore_index=True)
        .sort_values(["device_id", "time"], kind="stable")
        .reset_index(drop=True)
    )
