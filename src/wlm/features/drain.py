"""Compare steady background loss with intermittent demand on past pump-off minutes.

A tap draw creates a step, while a small leak changes the level even between
draws. A minimum of noisy 15-minute differences often misses a real leak.
This discrete filter marginalizes over plausible draw sizes and meter noise
for each candidate steady rate. No event labels or future pump state enter it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wlm.features.telemetry import diagnostic_thresholds


def _flow_evidence(values: np.ndarray, usable: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Return window log likelihood ratios versus no additional steady drain."""
    cfg = diagnostic_thresholds()
    # Estimate latent volume on a one-litre grid centred on each reading.
    bins = np.arange(-8, 9)
    # Normal use is intermittent (guide §11.3). Large jumps reset the filter.
    draws = ((0, 0.95), (5, 0.005), (6, 0.02), (7, 0.01), (8, 0.01), (9, 0.005))
    likelihood = np.zeros((len(values), len(rates)))
    state = None
    prior_center = None
    for minute, value in enumerate(values.T):
        adjusted = value[:, None] + minute * rates / 60
        center = np.rint(adjusted).astype(int)
        residual = adjusted - center
        emission = np.exp(-0.5 * ((bins - residual[:, :, None]) / cfg["meter_noise_l"]) ** 2)
        if state is None:
            mass = emission
        else:
            offset = bins + 8 + (center - prior_center)[:, :, None]
            predicted = np.zeros_like(state)
            for draw, weight in draws:
                index = offset + draw
                predicted += (
                    weight
                    * np.take_along_axis(state, index.clip(0, 16), axis=-1)
                    * ((index >= 0) & (index <= 16))
                )
            posterior = predicted * emission
            probability = posterior.sum(axis=2)
            valid = (
                usable[:, minute]
                & usable[:, minute - 1]
                & (np.abs(value - values[:, minute - 1]) < 16)
                & (probability.min(axis=1) > 1e-9)
            )
            likelihood[valid] += np.log(probability[valid])
            mass = np.where(valid[:, None, None], posterior, emission)
        state = mass / mass.sum(axis=-1, keepdims=True)
        prior_center = center
    return likelihood[:, 1:] - likelihood[:, :1]


def drain_evidence(
    raw: pd.DataFrame, times: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Require four non-overlapping, causal hours at a consistent rate."""
    result = np.zeros(len(times))
    burst = np.zeros(len(times))
    flow = np.zeros(len(times))
    if times.empty or raw.empty:
        return result, burst, flow
    frame = raw[["volume_l", "pump_on", "sensor_ok"]].copy()
    frame.index = pd.to_datetime(raw.ts, utc=True, format="mixed")
    frame["volume_l"] = frame.volume_l.where(frame.sensor_ok)
    minutes = frame.resample("min", closed="right", label="right").agg(
        {"volume_l": "median", "pump_on": "max"}
    )
    minute_index = pd.date_range(
        times.iloc[0] - pd.Timedelta(minutes=59), times.iloc[-1], freq="min"
    )
    minutes = minutes.reindex(minute_index)
    values = minutes.volume_l.to_numpy(float)
    usable = np.isfinite(values) & minutes.pump_on.eq(False).to_numpy()
    ends = minute_index.get_indexer(times)
    if np.any(ends < 59):
        raise ValueError("Drain evidence requires a minute-aligned grid.")
    blocks = ends[:, None] - np.arange(59, -1, -1)
    windows = np.nan_to_num(values)[blocks]
    good = usable[blocks]
    # A continuous burst changes the level even between household draws.
    # Do not infer flow across a refill or a discontinuous meter recovery.
    recent = windows[:, -30:]
    valid = good[:, -30:]
    check = (valid.sum(axis=1) >= 26) & (recent[:, 0] - recent[:, -1] > 15)
    if check.any():
        rates = np.array([0, 60, 90, 120, 150, 180, 210])
        fast = _flow_evidence(recent[check], valid[check], rates)
        burst[check] = fast.max(axis=1)
        flow[check] = rates[1:][fast.argmax(axis=1)]
    if len(times) < 13:
        return result, burst, flow
    evidence = _flow_evidence(windows, good, np.array([0.0, 4.0, 7.0, 10.0]))
    combined = sum(evidence[i : len(times) - 12 + i] for i in (0, 4, 8, 12))
    # A flow that has stopped must not keep firing through the following hours.
    result[12:] = np.where(evidence[12:].max(axis=1) > 0, combined.max(axis=1), 0.0)
    return result, burst, flow
