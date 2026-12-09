from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

_FORECAST_ERRORS_QUERY = text(
    """
    SELECT e.horizon_h, e.model_version, e.target_time, e.abs_error
    FROM forecast_errors AS e
    WHERE e.device_id = :device_id
      AND e.target_time > :window_start
      AND e.target_time <= :as_of
      AND e.model_version = (
          SELECT f.model_version
          FROM forecasts AS f
          WHERE f.device_id = e.device_id
            AND f.horizon_h = e.horizon_h
            AND f.made_at <= :as_of
          ORDER BY f.made_at DESC
          LIMIT 1
      )
      AND NOT EXISTS (
          SELECT 1
          FROM anomaly_scores AS a
          WHERE a.device_id = e.device_id
            AND a.time > e.target_time - INTERVAL '15 minutes'
            AND a.time <= e.target_time
            AND a.diagnosis IN (
                'sensor_invalid',
                'sensor_frozen',
                'sensor_blocked',
                'sensor_spike'
            )
      )
    """
)

_UPSERT_METRIC = text(
    """
    INSERT INTO monitoring_metrics (
        time, device_id, metric, value, model_version, details
    )
    VALUES (
        :time, :device_id, :metric, :value, :model_version, CAST(:details AS JSONB)
    )
    ON CONFLICT (device_id, metric, time)
    DO UPDATE SET
        value = EXCLUDED.value,
        model_version = EXCLUDED.model_version,
        details = EXCLUDED.details
    """
)


@dataclass(frozen=True)
class RollingMAE:
    horizon_h: int
    model_version: str
    sample_count: int
    mae: float | None


def _as_utc_timestamp(value: datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("as_of must be a valid timestamp.")
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _validate_thresholds(window_h: int, min_points: int) -> None:
    if window_h <= 0:
        raise ValueError("window_h must be greater than zero.")
    if min_points <= 0:
        raise ValueError("min_points must be greater than zero.")


def calculate_rolling_mae(
    errors: pd.DataFrame,
    *,
    as_of: datetime | pd.Timestamp,
    window_h: int = 48,
    min_points: int = 96,
) -> list[RollingMAE]:
    """Calculate matured forecast MAE per horizon and model version."""
    _validate_thresholds(window_h, min_points)

    required = {"target_time", "horizon_h", "model_version", "abs_error"}
    missing = required.difference(errors.columns)
    if missing:
        raise ValueError(f"errors is missing required columns: {', '.join(sorted(missing))}.")
    if errors.empty:
        return []

    frame = errors.loc[:, sorted(required)].copy()
    frame["target_time"] = pd.to_datetime(frame["target_time"], utc=True, errors="raise")
    frame["abs_error"] = pd.to_numeric(frame["abs_error"], errors="raise")
    if frame[["target_time", "horizon_h", "model_version", "abs_error"]].isna().any().any():
        raise ValueError("errors must not contain missing values in required columns.")
    if not frame["abs_error"].map(math.isfinite).all() or frame["abs_error"].lt(0).any():
        raise ValueError("abs_error values must be finite and non-negative.")
    if not frame["horizon_h"].isin((6, 24)).all():
        raise ValueError("horizon_h values must be 6 or 24.")

    as_of_utc = _as_utc_timestamp(as_of)
    window_start = as_of_utc - pd.Timedelta(hours=window_h)
    frame = frame.loc[frame["target_time"].gt(window_start) & frame["target_time"].le(as_of_utc)]

    results = []
    for (horizon_h, model_version), group in frame.groupby(
        ["horizon_h", "model_version"], sort=True
    ):
        sample_count = len(group)
        mae = float(group["abs_error"].mean()) if sample_count >= min_points else None
        results.append(
            RollingMAE(
                horizon_h=int(horizon_h),
                model_version=str(model_version),
                sample_count=sample_count,
                mae=mae,
            )
        )
    return results


def update_rolling_mae(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime | pd.Timestamp,
    window_h: int = 48,
    min_points: int = 96,
) -> list[RollingMAE]:
    """Compute rolling MAE from matured forecasts and persist available metrics."""
    _validate_thresholds(window_h, min_points)
    as_of_utc = _as_utc_timestamp(as_of)
    window_start = as_of_utc - pd.Timedelta(hours=window_h)
    with engine.connect() as connection:
        errors = pd.read_sql(
            _FORECAST_ERRORS_QUERY,
            connection,
            params={
                "device_id": device_id,
                "window_start": window_start.to_pydatetime(),
                "as_of": as_of_utc.to_pydatetime(),
            },
        )

    results = calculate_rolling_mae(
        errors,
        as_of=as_of_utc,
        window_h=window_h,
        min_points=min_points,
    )
    with engine.begin() as connection:
        for result in results:
            if result.mae is None:
                continue
            connection.execute(
                _UPSERT_METRIC,
                {
                    "time": as_of_utc.to_pydatetime(),
                    "device_id": device_id,
                    "metric": f"mae_{result.horizon_h}h_rolling",
                    "value": result.mae,
                    "model_version": result.model_version,
                    "details": json.dumps(
                        {
                            "sample_count": result.sample_count,
                            "window_h": window_h,
                        }
                    ),
                },
            )
    return results
