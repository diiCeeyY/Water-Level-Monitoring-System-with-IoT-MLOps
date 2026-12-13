from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_shift_deadlines

    return study_shift_deadlines


def test_acceleration_uses_only_past_and_rejects_one_draw(study):
    f = pd.DataFrame({"meter": np.zeros(800)})
    f.loc[770:, "meter"] = 100
    assert study.acceleration(f, 8).max() == 0
    f.loc[770:, "meter"] = np.arange(30) * 10
    assert study.acceleration(f, 8).iloc[780] >= 5
    pd.testing.assert_series_equal(
        study.acceleration(f, 8).iloc[:781], study.acceleration(f.iloc[:781], 8)
    )


def test_earlier_decision_is_not_a_shift_response(study):
    times = pd.date_range("2030-01-01", periods=60, freq="15min", tz="UTC")
    f = pd.DataFrame(dict(time=times, score=0.0, eligible=True, level=40.0, votes=0, duty=0.0))
    f.loc[0, "score"] = 1
    meta = dict(
        scenario="shift",
        shift=str(times[10]),
        divergence=str(times[11]),
        crossings=[str(times[34])],
    )
    m = study.evaluate(f, meta, times[0], None)["matches"][0]
    assert m["meets_6h"] and not m["timely_after_divergence"] and not m["opportunity"]


def test_three_grid_confirmation_and_low_level_override(study):
    times = pd.date_range("2030-01-01", periods=60, freq="15min", tz="UTC")
    f = pd.DataFrame(dict(time=times, score=1.0, eligible=True, level=40.0, votes=0, duty=0.0))
    f["8"] = 0.0
    meta = dict(
        scenario="shift", shift=str(times[0]), divergence=str(times[0]), crossings=[str(times[26])]
    )
    choice = dict(confirm=3, steps=8, multiple=5)
    result = study.evaluate(f, meta, times[0], choice)
    assert result["matches"][0]["timely_after_divergence"]
    assert result["alerts"] == [times[2].isoformat()]
    f["level"] = 24.0
    assert study.evaluate(f, meta, times[0], choice)["alerts"] == [times[0].isoformat()]
    f["eligible"] = False
    assert not study.evaluate(f, meta, times[0], choice)["alerts"]
