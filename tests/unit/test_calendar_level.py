"""Causal inputs and guard checks for the offline 24-hour study."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_calendar_level

    return study_calendar_level


def test_guard_keeps_low_forecasts_and_transitions_continuously(study):
    level = np.array([15.0, 39.99, 40.0, 45.0, 50.0, 90.0])
    result = study.guard(level, np.full(6, 30.0), np.full(6, 70.0))
    np.testing.assert_allclose(result, [30.0, 30.0, 30.0, 50.0, 70.0, 70.0])


def test_calendar_uses_local_weekend_and_no_target(study):
    frame = pd.DataFrame(
        dict(
            time=pd.DatetimeIndex(
                ["2035-07-06 23:45", "2035-07-07 00:15"], tz="Africa/Casablanca"
            ).tz_convert("UTC"),
            level=60.0,
            pump_frac_now=0.0,
            pump_frac_1h=0.0,
            outflow_lph_1h=10.0,
            outflow_lph_6h=20.0,
        )
    )
    x = study.inputs(frame)
    assert x.weekend.tolist() == [0, 1]
    assert x.next_weekend.tolist() == [1, 1]
    frame[study.TARGET] = [0.0, 100.0]
    pd.testing.assert_frame_equal(x, study.inputs(frame))
    pd.testing.assert_frame_equal(x.iloc[:1], study.inputs(frame.iloc[:1]))


def test_guard_does_not_hide_raw_model_error(study):
    frame = pd.DataFrame(
        dict(
            seed=1,
            week=1,
            level=[30.0, 60.0],
            naive=[30.0, 60.0],
            incumbent=[80.0, 40.0],
            l1=[0.0, 50.0],
            l2=[20.0, 60.0],
            target_level_24h=[80.0, 50.0],
        )
    )
    stats = study.assess(frame, 0.0)["summary"]
    assert stats["candidate"]["low_mae"] == 0
    assert stats["unguarded"]["low_mae"] == 80
    assert stats["candidate"]["passes"] == 1
    assert stats["unguarded"]["passes"] == 0
