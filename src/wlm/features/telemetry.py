"""Causal sensor and pump diagnostics from the unaggregated stream."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from wlm.alerts.rules import AlertPolicy
from wlm.tank import load_tank_config


@lru_cache(maxsize=1)
def diagnostic_thresholds() -> dict[str, float]:
    return AlertPolicy.load().thresholds


def _ns(values) -> np.ndarray:
    return pd.to_datetime(values, utc=True).to_numpy(dtype="datetime64[ns]").astype("int64")


def _window_sum(series: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    counts = np.cumsum(np.r_[0, series])
    return counts[right] - counts[left]


def _pump_attempts(times, levels, pump, right, targets, intervals):
    """Count distinct dry starts. A repeated look at one failed run never confirms it."""
    tank = load_tank_config()
    timeout = int(tank.dry_run_timeout_minutes * 60e9)
    on = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
    if not len(on):
        return np.zeros_like(right)
    off = np.r_[np.flatnonzero(~pump & np.r_[False, pump[:-1]]), len(times)][: len(on)]
    end = np.searchsorted(times, times[on] + timeout)
    candidate_times = np.r_[times, np.iinfo(np.int64).max][end]
    observed = (end < len(times)) & (end <= off)
    end = np.minimum(end, len(times) - 1)
    observed &= times[end] - times[on] <= timeout + intervals[end]
    adjacent_intervals = np.maximum(intervals[:-1], intervals[1:])
    gaps = np.r_[False, np.diff(times) > adjacent_intervals * 2]
    observed &= _window_sum(gaps, on + 1, end + 1) == 0
    failed = observed & (levels[end] - levels[on] < tank.dry_run_min_rise_pct)
    # Reset after a successful run, including one that refills in less than ten minutes.
    start_level = levels[on][
        np.maximum(0, np.searchsorted(on, np.arange(len(pump)), side="right") - 1)
    ]
    refilled = (pump | np.r_[False, pump[:-1]]) & (levels - start_level >= 5)
    success = np.maximum.accumulate(np.where(refilled, np.arange(len(pump)) + 1, 0))
    last_success = np.r_[0, success][right]
    last_attempt = np.searchsorted(candidate_times, targets, side="right")
    last_ok = np.maximum.accumulate(np.where(~failed, np.arange(len(on)) + 1, 0))
    after_reset = last_attempt - np.r_[0, last_ok][last_attempt]
    since_refill = last_attempt - np.searchsorted(end, last_success)
    return np.minimum(after_reset, since_refill).clip(min=0)


def raw_diagnostics(
    raw: pd.DataFrame, grid_times, *, window: pd.Timedelta = pd.Timedelta(hours=1)
) -> pd.DataFrame:
    """Aggregate past observations in (t - window, t]. No sample after t is eligible."""
    thresholds = diagnostic_thresholds()
    ts = pd.to_datetime(raw.ts, utc=True, format="mixed")
    order = np.argsort(ts.to_numpy(dtype="datetime64[ns]"), kind="stable")
    frame = raw.iloc[order]
    times = _ns(ts.iloc[order])
    targets = _ns(grid_times)
    size = len(targets)
    minute = 60_000_000_000
    dist = frame.get("distance_cm", pd.Series(np.nan, index=frame.index)).to_numpy(float)
    ok = frame.get("sensor_ok", pd.Series(True, index=frame.index)).fillna(False).to_numpy(
        bool
    ) & np.isfinite(dist)
    pump = frame.get("pump_on", pd.Series(False, index=frame.index)).to_numpy(bool)
    levels = frame.get("level_pct", pd.Series(np.nan, index=frame.index)).to_numpy(float)
    levels = np.where(ok, levels, np.nan)
    dist = np.where(ok, dist, np.nan)
    live = frame.get("source", pd.Series("", index=frame.index)).eq("wokwi").to_numpy()
    sample_intervals = np.where(live, 5_000_000_000, minute)
    left = np.searchsorted(times, targets - window.value, side="right")
    right = np.searchsorted(times, targets, side="right")
    half = np.searchsorted(times, targets - 30 * minute, side="right")
    quarter = np.searchsorted(times, targets - 15 * minute, side="right")
    counts = _window_sum(ok, left, right)
    latest_live = np.r_[False, live][right]
    step = np.where(latest_live, 5_000_000_000, minute)
    expected = np.maximum(right - left, window.value / step)
    invalid = 1 - counts / expected
    # Confirm a full quarter of invalid readings at each sample time. A
    # dropout can straddle two grid buckets and still warrant a diagnosis.
    sample_end = np.arange(1, len(times) + 1)
    sample_start = np.searchsorted(times, times - 15 * minute, side="right")
    invalid_quarter = (sample_end - sample_start >= 15 * minute / sample_intervals) & (
        _window_sum(ok, sample_start, sample_end) == 0
    )
    # Exact equality over the entire hour is required for a frozen sensor.
    std = np.zeros(size)
    short_std = np.full(size, np.nan)
    frozen = np.zeros(size, dtype=bool)
    quarter_std = np.full(size, np.nan)
    unique = np.zeros(size, dtype=int)
    jumps = np.zeros(size)
    diff = np.diff(dist, prepend=np.nan) if len(dist) else dist
    spike = np.zeros(len(times), dtype=bool)
    limit = thresholds["sensor_spike_cm"]
    if len(times) >= 3:
        # Confirm on the following reading. A step into a persistent blockage is not a spike.
        # A saturated reading can truncate the apparent jump. Require an
        # isolated hardware limit between two physically plausible readings.
        tank = load_tank_config()
        inside = (dist >= tank.distance_full_cm) & (dist <= tank.distance_empty_cm)
        clipped = (
            ((dist[1:-1] == tank.valid_min_cm) | (dist[1:-1] == tank.valid_max_cm))
            & inside[:-2]
            & inside[2:]
        )
        jump = (np.abs(diff[1:-1]) > limit) & (np.abs(diff[2:]) > limit)
        spike[2:] = (
            (jump | clipped)
            & (np.abs(dist[2:] - dist[:-2]) <= thresholds["spike_neighbor_cm"])
            & (times[2:] - times[:-2] <= 4 * minute)
        )
    recovered = np.zeros(len(times), dtype=bool)
    if len(times) >= 2:
        for index in np.flatnonzero(np.abs(diff) > limit):
            interval = 5_000_000_000 if live[index] else minute
            previous_start = np.searchsorted(times, times[index] - 15 * minute, side="left")
            previous = slice(previous_start, index)
            expected_previous = 15 * minute / interval
            stable_blocked = (
                index > previous_start
                and times[index] - times[index - 1] <= 2 * interval
                and np.count_nonzero(ok[previous]) >= 0.8 * expected_previous
                and np.std(dist[previous][ok[previous]]) < thresholds["blocked_std_cm"]
                and np.isfinite(levels[previous]).any()
                and np.nanmedian(levels[previous]) >= thresholds["blocked_level_pct"]
                and not pump[previous].any()
                and levels[index] < thresholds["blocked_level_pct"] - 10
            )
            recovered[index] = stable_blocked
    for i, (a, b, c) in enumerate(zip(left, right, half, strict=True)):
        values = dist[a:b][ok[a:b]]
        if len(values):
            std[i] = np.std(values)
            unique[i] = len(np.unique(values))
            jumps[i] = np.max(np.abs(diff[a:b]), initial=0, where=np.isfinite(diff[a:b]))
        recent = dist[c:b][ok[c:b]]
        if len(np.unique(times[c:b][ok[c:b]] // minute)) >= 24:
            short_std[i] = np.std(recent)
            frozen[i] = np.ptp(recent) == 0
        q = quarter[i]
        if len(np.unique(times[q:b][ok[q:b]] // minute)) >= 12:
            quarter_std[i] = np.std(dist[q:b][ok[q:b]])
    failed = np.zeros(size, dtype=int)
    complete = np.zeros(size, dtype=bool)
    if len(times):
        failed = _pump_attempts(times, levels, pump, right, targets, sample_intervals)
        complete = (targets - times[0] >= window.value - step) & (
            counts >= 0.5 * window.value / step
        )
    return pd.DataFrame(
        {
            "time": pd.to_datetime(targets, utc=True, unit="ns"),
            "dist_std_1h": std,
            "dist_nunique_1h": unique,
            "invalid_frac_1h": invalid,
            "max_abs_step_1h": jumps,
            "full_sensor_window": complete,
            "dist_std_30m": short_std,
            "frozen_30m": frozen,
            "dist_std_15m": quarter_std,
            "invalid_15m": _window_sum(invalid_quarter, quarter, right) > 0,
            "spikes_1h": _window_sum(spike, left, right),
            "spike_confirmed": _window_sum(spike, quarter, right) > 0,
            "blocked_sensor_recovery": _window_sum(recovered, left, right) > 0,
            "pump_starts_1h": _window_sum(pump, left, right) > 0,
            "pump_active_15m": _window_sum(pump, quarter, right) > 0,
            "failed_pump_attempts": failed,
        }
    )
