"""Remaining autonomy estimation models A1, A2, and A3 (PROJECT_GUIDE.md §13.7).

Three complementary autonomy estimates:
  - A1 (Current-rate): (V_now - V_crit) / r, where r is recent 6h median outflow (floored at 2 L/h).
  - A2 (Profile-based): Integrates expected consumption forward from as_of until reaching V_crit
    (capped at 72h).
  - A3 (Forecast-based): Piecewise-linear crossing through (0, level_now), (6, f6), (24, f24)
    at critical_pct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

DEFAULT_CAPACITY_L: Final[float] = 1178.0
DEFAULT_CRITICAL_PCT: Final[float] = 15.0
DEFAULT_WARNING_PCT: Final[float] = 25.0
MIN_DRAIN_RATE_LPH: Final[float] = 2.0
MAX_AUTONOMY_HOURS: Final[float] = 72.0


@dataclass(frozen=True)
class AutonomyEstimates:
    """Container for the three autonomy estimates."""

    a1_current_rate_hours: float
    a2_profile_hours: float
    a3_forecast_eta_hours: float | None  # None if no critical crossing within 24h


def compute_a1_current_rate(
    volume_l_now: float,
    recent_outflow_lph: float,
    *,
    capacity_l: float = DEFAULT_CAPACITY_L,
    critical_pct: float = DEFAULT_CRITICAL_PCT,
) -> float:
    """A1: Simple current drain-rate autonomy in hours."""
    v_crit = capacity_l * (critical_pct / 100.0)
    usable_water = volume_l_now - v_crit
    if usable_water <= 0.0:
        return 0.0

    rate = max(MIN_DRAIN_RATE_LPH, float(recent_outflow_lph))
    hours = usable_water / rate
    return min(MAX_AUTONOMY_HOURS, float(hours))


def compute_a2_profile_based(
    volume_l_now: float,
    start_time: pd.Timestamp,
    profile: pd.DataFrame,
    *,
    activity_ratio: float = 1.0,
    capacity_l: float = DEFAULT_CAPACITY_L,
    critical_pct: float = DEFAULT_CRITICAL_PCT,
    timezone: str = "Africa/Casablanca",
    max_hours: float = MAX_AUTONOMY_HOURS,
) -> float:
    """A2: Forward integration through diurnal consumption profile until critical level."""
    v_crit = capacity_l * (critical_pct / 100.0)
    current_vol = float(volume_l_now)
    if current_vol <= v_crit:
        return 0.0

    ratio = max(0.5, min(2.5, float(activity_ratio)))
    t = pd.Timestamp(start_time)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")

    profile_map = profile.set_index(["local_hour", "is_weekend"])["expected_outflow_lph"].to_dict()

    step_minutes = 15
    step_hours = step_minutes / 60.0
    elapsed_hours = 0.0
    sim_t = t

    while elapsed_hours < max_hours and current_vol > v_crit:
        local_t = sim_t.tz_convert(timezone)
        h = local_t.hour
        is_wknd = local_t.day_of_week >= 5
        rate = profile_map.get((h, is_wknd), 18.0) * ratio
        drain_step = rate * step_hours

        current_vol -= drain_step
        elapsed_hours += step_hours
        sim_t += pd.Timedelta(minutes=step_minutes)

    return min(max_hours, float(elapsed_hours))


def compute_a3_forecast_crossing(
    level_now: float,
    f6: float,
    f24: float,
    *,
    critical_pct: float = DEFAULT_CRITICAL_PCT,
) -> float | None:
    """A3: Piecewise-linear crossing ETA through (0, level_now), (6, f6), (24, f24).

    Returns the earliest time in hours in [0, 24] when water level is predicted
    to reach critical_pct, or None if no crossing occurs.
    """
    l0 = float(level_now)
    l6 = float(f6)
    l24 = float(f24)

    if l0 <= critical_pct:
        return 0.0

    # Segment 1: [0, 6h]
    if l6 <= critical_pct:
        # Crosses in segment 1
        t = 6.0 * (l0 - critical_pct) / (l0 - l6)
        return float(np.clip(t, 0.0, 6.0))

    # Segment 2: [6h, 24h]
    if l24 <= critical_pct:
        # Crosses in segment 2
        t = 6.0 + 18.0 * (l6 - critical_pct) / (l6 - l24)
        return float(np.clip(t, 6.0, 24.0))

    return None


def compute_all_autonomy(
    level_now: float,
    volume_l_now: float,
    as_of: pd.Timestamp,
    recent_outflow_lph: float,
    f6: float,
    f24: float,
    profile: pd.DataFrame,
    *,
    capacity_l: float = DEFAULT_CAPACITY_L,
    critical_pct: float = DEFAULT_CRITICAL_PCT,
    timezone: str = "Africa/Casablanca",
) -> AutonomyEstimates:
    """Convenience helper computing all three autonomy metrics for a given step."""
    a1 = compute_a1_current_rate(
        volume_l_now, recent_outflow_lph, capacity_l=capacity_l, critical_pct=critical_pct
    )
    a2 = compute_a2_profile_based(
        volume_l_now,
        as_of,
        profile,
        capacity_l=capacity_l,
        critical_pct=critical_pct,
        timezone=timezone,
    )
    a3 = compute_a3_forecast_crossing(level_now, f6, f24, critical_pct=critical_pct)
    return AutonomyEstimates(
        a1_current_rate_hours=a1,
        a2_profile_hours=a2,
        a3_forecast_eta_hours=a3,
    )
