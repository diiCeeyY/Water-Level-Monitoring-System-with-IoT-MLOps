"""Forecast repeated critical troughs using observations available at issue time."""

import numpy as np
import pandas as pd


def recurring_low(raw: pd.DataFrame, origins, critical: float) -> np.ndarray:
    """Require repeated crossings on different days and sustained high pump duty.

    Prior-day windows end at least twelve hours before the decision. A weekly
    duty estimate resists a single unusually quiet day. Missing bins cannot
    contribute evidence of pump activity.
    """
    times = pd.DatetimeIndex(pd.to_datetime(origins, utc=True))
    ts = pd.to_datetime(raw.ts, utc=True, format="mixed")
    frame = raw.set_index(ts).sort_index()
    valid = frame.loc[frame.sensor_ok.fillna(False) & frame.level_pct.between(0, 100)]
    low = valid.level_pct.le(critical)
    above = valid.index.to_series().where(~low & low.shift(fill_value=True)).ffill()
    crossing = (
        low
        & ~low.shift(fill_value=True)
        & (valid.index.to_series() - above >= pd.Timedelta(hours=6))
    )
    # Require corroboration near the trough. A critical reading can be
    # brief when the pump is active. Its preceding sample should already
    # be near critical, even if noise puts it just above the crossing.
    gaps = valid.index.to_series().diff()
    adjacent = gaps.gt(pd.Timedelta(0)) & gaps.le(pd.Timedelta(minutes=15))
    near_before = adjacent & valid.level_pct.shift().le(critical + 1)
    # A sustained low also qualifies. The latest prior window ends 12h
    # before issue, so this confirmation is at least 11h45 in the past.
    sustained = (adjacent & low).shift(-1, fill_value=False)
    confirmed = crossing & (near_before | sustained)
    past = valid.index[confirmed]
    votes = np.zeros(len(times), dtype=int)
    for day in range(1, 8):
        previous = times - pd.Timedelta(days=day)
        votes += past.searchsorted(previous + pd.Timedelta(hours=12), side="right") > (
            past.searchsorted(previous + pd.Timedelta(hours=6), side="left")
        )
    duty = (
        frame.pump_on.where(frame.sensor_ok).resample("15min", closed="right", label="right").mean()
    )
    weekly = duty.rolling(7 * 96, min_periods=6 * 96).mean().reindex(times)
    return (votes >= 2) & weekly.ge(0.5).to_numpy()
