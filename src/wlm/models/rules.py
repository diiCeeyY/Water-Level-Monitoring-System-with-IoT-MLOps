"""Deterministic diagnosis layer for anomaly detection (PROJECT_GUIDE.md §14.4).

Sensor integrity takes precedence over pump and flow diagnoses. Raw half-hour
and quarter-hour statistics support the faster sensor checks. Grid-only callers
retain the hourly fallback. The learned Isolation Forest schema stays fixed.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from wlm.features.telemetry import diagnostic_thresholds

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
    cfg = diagnostic_thresholds()
    invalid_frac = float(row.get("invalid_frac_1h", 0.0))
    dist_std_1h = float(row.get("dist_std_1h", 1.0))
    dist_nunique_1h = int(row.get("dist_nunique_1h", 10))
    max_abs_step_1h = float(row.get("max_abs_step_1h", 0.0))
    level = float(row.get("level", 50.0))
    pump_frac_1h = float(row.get("pump_frac_1h", 0.0))
    d_level_1h = float(row.get("d_level_1h", 0.0))
    min_outflow_6h = float(row.get("min_outflow_6h", 0.0))
    night_outflow = float(row.get("night_outflow_lph", 0.0))
    blocked_std = row.get("dist_std_15m")
    if blocked_std is None or pd.isna(blocked_std):
        blocked_std = row.get("dist_std_30m", dist_std_1h)

    # 1. Invalid or missing sensor signal
    if invalid_frac > 0.5 or row.get("invalid_15m", False):
        return DIAGNOSIS_SENSOR_INVALID

    # 2. Frozen sensor (physical noise is missing: std ~ 0, identical readings)
    recent = row.get("frozen_30m", False)
    if (pd.notna(recent) and recent) or (
        row.get("full_sensor_window", True)
        and pd.notna(row.get("dist_std_30m", dist_std_1h))
        and dist_std_1h < cfg["frozen_std_cm"]
        and dist_nunique_1h == 1
    ):
        return DIAGNOSIS_SENSOR_FROZEN

    if row.get("blocked_sensor_recovery", False):
        return DIAGNOSIS_SENSOR_SPIKE

    # 3. Blocked sensor (stuck high level >= 90 with tiny variance, pump idle).
    # Prefer the shorter raw window when available; older feature rows retain the 30m proxy.
    if (
        float(blocked_std) < cfg["blocked_std_cm"]
        and level >= cfg["blocked_level_pct"]
        and not row.get("pump_active_15m", row.get("pump_starts_1h", pump_frac_1h > 0))
    ):
        return DIAGNOSIS_SENSOR_BLOCKED

    # 4. Sensor spike (sudden reading step > 25 cm)
    if row.get("spike_confirmed", max_abs_step_1h > cfg["sensor_spike_cm"]):
        return DIAGNOSIS_SENSOR_SPIKE

    # 5. Pump running dry / no flow (pump on significantly without expected level rise)
    # Older, grid-only bundles lack individual starts. Use the grid proxy only there.
    if row.get("failed_pump_attempts", pump_frac_1h >= 0.6 and d_level_1h < 1.0):
        return DIAGNOSIS_PUMP_NO_FLOW

    # Persistent high drain with the pump off. Isolated draws do not qualify.
    if row.get("burst_log_ratio", 0) >= cfg["burst_log_ratio"]:
        return DIAGNOSIS_SURGE if row["burst_flow_lph"] >= cfg["surge_mean_lph"] else DIAGNOSIS_LEAK
    floor = float(row.get("min_outflow_45m", 0))
    peak = float(row.get("max_outflow_45m", floor))
    if (
        "burst_log_ratio" not in row
        and floor >= max(cfg["burst_min_lph"], 0.4 * peak)
        and float(row.get("mean_outflow_45m", 0)) >= cfg["burst_mean_lph"]
    ):
        return (
            DIAGNOSIS_SURGE if row["mean_outflow_45m"] > cfg["surge_mean_lph"] else DIAGNOSIS_LEAK
        )

    # 6. Leak suspected (statistical anomaly + persistent minimum or night drain,
    #    or continuous non-zero minimum flow)
    if row.get("steady_drain_log_ratio", 0) >= cfg["steady_drain_log_ratio"] or (
        is_anomalous
        and (min_outflow_6h > leak_floor or (pump_frac_1h < 0.05 and night_outflow > night_thr))
    ):
        return DIAGNOSIS_LEAK

    if pump_frac_1h >= 0.05 and d_level_1h >= 5.0:
        return DIAGNOSIS_NORMAL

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
        for i, row in enumerate(features.to_dict(orient="records"))
    ]
    return pd.Series(diagnoses, index=features.index, name="diagnosis")
