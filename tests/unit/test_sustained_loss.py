"""Short-window detector regression checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_sustained_loss

    return study_sustained_loss


def test_threshold_boundaries_priority_and_missing_flow(study):
    f = pd.DataFrame(
        dict(
            current=["normal", "normal", "sensor_blocked", "normal", "normal"],
            fast_floor=[9.0, 8.0, 10.0, np.nan, 0.0],
            slow_floor=[0.0, 0.0, 4.0, np.nan, 1.0],
            burst=[0.995, 1.0, 1.0, 1.0, 0.0],
            slow=[0.0, 0.0, 1.0, 1.0, 0.98],
        )
    )
    assert study.signal(f, 9, 0, 0.995, 0.98).tolist() == [True, False, False, False, True]


def test_episode_requires_two_fresh_votes_and_respects_end(study):
    t = pd.Series(pd.date_range("2038-01-01", periods=8, freq="15min", tz="UTC"))
    event = dict(start=t[1].isoformat(), end=t[5].isoformat())

    def score(mask):
        return study.event_delay(t, np.array(mask, dtype=bool), event)

    assert score([1, 1, 1, 0, 0, 0, 0, 0])["confirmation"] is None
    assert score([0, 1, 0, 1, 0, 0, 0, 0])["confirmation"] == 30
    assert score([0, 0, 0, 0, 1, 1, 0, 0])["confirmation"] is None


def test_future_readings_do_not_change_trailing_scores(study):
    t = pd.date_range("2038-01-01", periods=420, freq="min", tz="UTC")
    f = pd.DataFrame(
        dict(
            device_id="tank-01",
            ts=t,
            volume_l=np.linspace(950, 450, len(t)),
            pump_on=False,
            sensor_ok=True,
        )
    )
    times = pd.Series(t[300:380:15])
    prefix = study.base.trailing_features(f.iloc[:380], times)
    f.loc[380:, "volume_l"] = 0
    pd.testing.assert_frame_equal(prefix, study.base.trailing_features(f, times))


def test_pump_intervals_are_ineligible(study):
    t = pd.date_range("2038-01-01", periods=360, freq="min", tz="UTC")
    f = pd.DataFrame(dict(device_id="tank-01", ts=t, volume_l=700.0, pump_on=True, sensor_ok=True))
    x = study.base.trailing_features(f, pd.Series(t[-3:]))
    assert not x.burst_usable.any() and not x.slow_usable.any()
