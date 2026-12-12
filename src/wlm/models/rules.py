"""Deterministic diagnosis layer for anomaly detection (PROJECT_GUIDE.md §14.4).

A priority-ordered decision list (first match wins) classifying grid intervals:
  1. sensor_invalid:          sensor_ok is false or valid_frac_1h < 0.5
  2. sensor_frozen:           identical recent readings or flat hourly signal
  3. sensor_blocked:          dist_std_30m < 0.10 and level >= 90 and pump_frac_1h < 0.05
  4. sensor_spike:            max_abs_step_1h > 25.0 cm
  5. pump_no_flow:            pump_frac_1h > 0.6 and d_level_1h < 1.0 (dry-run condition)
  6. leak_suspected:          anomalous + (min_outflow_6h > leak_floor or night_outflow > night_thr)
  7. unexpected_consumption:  anomalous (daytime or variable surge)
  8. normal:                  none of the above
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

DIAGNOSIS_SENSOR_INVALID: Final = "sensor_invalid"
DIAGNOSIS_SENSOR_FROZEN: Final = "sensor_frozen"
DIAGNOSIS_SENSOR_BLOCKED: Final = "sensor_blocked"
DIAGNOSIS_SENSOR_SPIKE: Final = "sensor_spike"
DIAGNOSIS_PUMP_NO_FLOW: Final = "pump_no_flow"
DIAGNOSIS_LEAK: Final = "leak_suspected"
DIAGNOSIS_SURGE: Final = "unexpected_consumption"
DIAGNOSIS_NORMAL: Final = "normal"

DEFAULT_LEAK_FLOOR_LPH: Final[float] = 2.0  # L/h minimum continuous drain
DEFAULT_NIGHT_THR_LPH: Final[float] = 5.0  # L/h night threshold


def diagnose_row(
    row: dict[str, Any] | pd.Series,
    is_anomalous: bool = False,
    *,
    leak_floor: float = DEFAULT_LEAK_FLOOR_LPH,
    night_thr: float = DEFAULT_NIGHT_THR_LPH,
) -> str:
    """Classify a single feature row using the priority decision tree.

    Parameters
    ----------
    row:           Dictionary or Series containing anomaly feature values.
    is_anomalous:  Boolean flag indicating if statistical detector (IF) flagged this row.
    leak_floor:    Minimum 6-hour continuous outflow (L/h) to diagnose a slow leak.
    night_thr:     Nighttime outflow threshold (L/h) to diagnose leak.

    Returns
    -------
    Diagnosis label string.
    """
    valid_frac_1h = float(row.get("invalid_frac_1h", 0.0))
    dist_std_1h = float(row.get("dist_std_1h", 1.0))
    dist_nunique_1h = int(row.get("dist_nunique_1h", 10))
    max_abs_step_1h = float(row.get("max_abs_step_1h", 0.0))
    level = float(row.get("level", 50.0))
    pump_frac_1h = float(row.get("pump_frac_1h", 0.0))
    d_level_1h = float(row.get("d_level_1h", 0.0))
    min_outflow_6h = float(row.get("min_outflow_6h", 0.0))
    night_outflow = float(row.get("night_outflow_lph", 0.0))

    # 1. Invalid or missing sensor signal
    if valid_frac_1h > 0.5:
        return DIAGNOSIS_SENSOR_INVALID

    # 2. Frozen sensor (physical noise is missing: std ~ 0, identical readings)
    flag = row.get("frozen_30m", False)
    recent_frozen = pd.notna(flag) and bool(flag)
    hourly_flat = dist_std_1h < 0.02 and dist_nunique_1h <= 1
    covered = "dist_std_30m" not in row or pd.notna(row["dist_std_30m"])
    if recent_frozen or (hourly_flat and covered):
        return DIAGNOSIS_SENSOR_FROZEN

    # 3. Blocked sensor (stuck high level >= 90 with tiny variance, pump idle)
    # Legacy feature rows only carry the hourly statistic.
    blocked_std = float(row.get("dist_std_30m", dist_std_1h))
    if blocked_std < 0.10 and level >= 90.0 and pump_frac_1h < 0.05:
        return DIAGNOSIS_SENSOR_BLOCKED

    # 4. Sensor spike (sudden reading step > 25 cm)
    if max_abs_step_1h > 25.0:
        return DIAGNOSIS_SENSOR_SPIKE

    # 5. Pump running dry / no flow (pump on significantly without expected level rise)
    if (pump_frac_1h >= 0.15 and d_level_1h < 1.0 and level <= 36.0) or (
        pump_frac_1h >= 0.6 and d_level_1h < 1.0
    ):
        return DIAGNOSIS_PUMP_NO_FLOW

    # 6. Leak suspected (statistical anomaly + persistent minimum or night drain,
    #    or continuous non-zero minimum flow)
    if (min_outflow_6h >= leak_floor and night_outflow >= 1.5) or (
        is_anomalous and ((min_outflow_6h > leak_floor) or (night_outflow > night_thr))
    ):
        return DIAGNOSIS_LEAK

    if is_anomalous:
        return DIAGNOSIS_SURGE

    # 7. Normal
    return DIAGNOSIS_NORMAL


def diagnose_dataframe(
    features: pd.DataFrame,
    anomalous_mask: np.ndarray | pd.Series | None = None,
    *,
    leak_floor: float = DEFAULT_LEAK_FLOOR_LPH,
    night_thr: float = DEFAULT_NIGHT_THR_LPH,
) -> pd.Series:
    """Vectorized / batch diagnosis over an anomaly features DataFrame."""
    if anomalous_mask is None:
        anomalous_mask = np.zeros(len(features), dtype=bool)
    else:
        anomalous_mask = np.asarray(anomalous_mask, dtype=bool)

    diagnoses = [
        diagnose_row(
            row,
            bool(anomalous_mask[i]),
            leak_floor=leak_floor,
            night_thr=night_thr,
        )
        for i, (_, row) in enumerate(features.iterrows())
    ]
    return pd.Series(diagnoses, index=features.index, name="diagnosis")
