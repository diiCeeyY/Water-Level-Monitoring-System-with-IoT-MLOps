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


def _flow_evidence(
    values: np.ndarray,
    usable: np.ndarray,
    rates: np.ndarray,
    *,
    draws=((0, 0.95), (5, 0.005), (6, 0.02), (7, 0.01), (8, 0.01), (9, 0.005)),
) -> np.ndarray:
    """Return window log likelihood ratios versus no additional steady drain."""
    cfg = diagnostic_thresholds()
    # Estimate latent volume on a one-litre grid centred on each reading.
    bins = np.arange(-8, 9)
    # Normal use is intermittent (guide §11.3). Large jumps reset the filter.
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


def _burst_evidence(windows, good, pump, cfg):
    """Compare pump-off loss at three durations, keeping the strongest rate."""
    burst = np.zeros(len(windows))
    flow = np.zeros(len(windows))
    offsets = np.arange(-7, 8)
    slopes = windows[:, -30:].reshape(-1, 2, 15) @ offsets / (offsets @ offsets)
    # A continuous burst changes the level even between household draws.
    # Do not infer flow across a refill or a discontinuous meter recovery.
    recent = windows[:, -30:]
    valid = good[:, -30:]
    check = (valid.sum(axis=1) >= 26) & (recent[:, 0] - recent[:, -1] > 15)
    # Resolve hypotheses on either side of the consumption-surge cutoff.
    # A 30 L/h step can round a sub-cutoff loss up to the cutoff itself.
    surge = cfg["surge_mean_lph"]
    rates = np.unique([0, 60, 90, 120, 150, 180, 210, surge - 10, surge, surge + 10])

    def compare(rows, width):
        if not rows.size:
            return
        scores = _flow_evidence(windows[rows, -width:], good[rows, -width:], rates)
        best = scores.max(axis=1)
        stronger = best > burst[rows]
        selected = rows[stronger]
        burst[selected] = best[stronger]
        flow[selected] = rates[1:][scores[stronger].argmax(axis=1)]

    compare(np.flatnonzero(check), 30)
    # A refill can split a burst across two pump-off intervals. Accumulate
    # only adjacent pump-off drops and reset the filter at each interruption.
    extended = windows[:, -45:]
    mask = good[:, -45:]
    pairs = mask[:, 1:] & mask[:, :-1]
    drop = np.where(pairs, -np.diff(extended, axis=1), 0).sum(axis=1)
    candidates = np.flatnonzero((mask.sum(axis=1) >= 26) & mask[:, -15:].all(axis=1) & (drop > 15))
    if candidates.size:
        # Require the latest quarter to support a steady slope. A single
        # large draw near the end of the window can mimic a sustained loss.
        recent_drop = extended[candidates, -15:]
        slope = slopes[candidates, -1]
        scatter = (recent_drop - slope[:, None] * offsets).std(axis=1)
        smooth = scatter <= cfg["meter_noise_l"]
        # A refill leaves fewer uninterrupted observations. In that case
        # require the last quarter alone to meet the full likelihood cutoff.
        refilled = pump[candidates, -45:-15].any(axis=1)
        confirmed = np.zeros(len(candidates), dtype=bool)
        if refilled.any():
            post = _flow_evidence(recent_drop[refilled], mask[candidates[refilled], -15:], rates)
            confirmed[refilled] = post.max(axis=1) >= cfg["burst_log_ratio"]
        candidates = candidates[(slope < 0) & (smooth | confirmed)]
        compare(candidates, 45)
    # A large household draw can reset the likelihood mid-burst. Use a
    # full hour only with consistent pump-off slopes in both last quarters.
    running = -60 * slopes >= cfg["burst_min_lph"]
    reset = (np.diff(windows, axis=1) <= -16).any(axis=1)
    sustained = np.flatnonzero(good.all(axis=1) & running.all(axis=1) & reset)
    compare(sustained, 60)
    fast_loss = burst >= cfg["burst_log_ratio"]
    stopped = good[:, -15:].all(axis=1) & ~running[:, -1]
    burst[stopped] = 0
    flow[stopped] = 0
    return burst, flow, fast_loss


def _recent_support(evidence: np.ndarray) -> np.ndarray:
    """Require consecutive hourly estimates to support the same rate."""
    supported = evidence > 0
    supported[1:] &= evidence[:-1] > 0
    supported[0] = False
    return supported


def drain_evidence(
    raw: pd.DataFrame, times: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare steady loss over six hours with evidence from the latest hour."""
    result = np.zeros(len(times))
    if times.empty or raw.empty:
        return result, result.copy(), result.copy()
    frame = raw[["volume_l", "pump_on", "sensor_ok"]].copy()
    frame.index = pd.to_datetime(raw.ts, utc=True, format="mixed")
    frame["volume_l"] = frame.volume_l.where(frame.sensor_ok)
    minutes = frame.resample("min", closed="right", label="right").agg(
        {"volume_l": "median", "pump_on": "max"}
    )
    minute_index = pd.date_range(
        times.iloc[0] - pd.Timedelta(minutes=359), times.iloc[-1], freq="min"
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
    cfg = diagnostic_thresholds()
    pump = minutes.pump_on.eq(True).to_numpy()[blocks]
    burst, flow, fast_loss = _burst_evidence(windows, good, pump, cfg)
    if len(times) < 13:
        return result, burst, flow
    rates = np.array([0.0, 4.0, 7.0, 10.0])
    evidence = _flow_evidence(windows, good, rates)
    # A fast loss contaminates the hourly slow-loss estimate even after
    # flow has stopped. Discard that hour from the slow hypothesis.
    fast_hour = pd.Series(fast_loss).rolling(4, min_periods=1).max()
    evidence[fast_hour.to_numpy(bool)] = 0
    combined = sum(evidence[i : len(times) - 12 + i] for i in (0, 4, 8, 12))
    # A weak positive score at one rate cannot revive an old loss at another.
    support = _recent_support(evidence)
    result[12:] = np.where(support[12:], combined, 0.0).max(axis=1)
    # A 4 L/h loss is close to meter noise in each hour. Carry the latent
    # volume through the full six-hour window for this rate, using the two
    # common tap sizes in the demand model. Larger draws reset the filter.
    # Require the most recent two hours to contribute their share of evidence.
    latest, previous = evidence[20:, 0], evidence[16:-4, 0]
    active = (
        np.flatnonzero(
            support[20:, 0]
            & (previous > 0)
            & (latest + previous >= cfg["steady_drain_log_ratio"] / 3)
        )
        + 20
    )
    if active.size:
        history = ends[active, None] - np.arange(359, -1, -1)
        continuous = _flow_evidence(
            np.nan_to_num(values)[history],
            usable[history],
            rates[:2],
            draws=((0, 0.95), (6, 0.03), (8, 0.02)),
        )
        result[active] = np.maximum(result[active], continuous[:, 0])
    return result, burst, flow
