"""Regression checks for the offline draw-frequency experiment."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_draw_frequency

    return study_draw_frequency


def test_draw_evidence_uses_only_available_history(study):
    frame = pd.DataFrame({"meter": np.zeros(9 * 96)})
    end = 8 * 96
    frame.loc[end - 10 :, "meter"] = np.arange(len(frame) - end + 10) * 24.0
    prefix = study.draw_score(frame.iloc[:end])
    assert prefix.iloc[-1] > 16
    assert prefix.iloc[: 5 * 96].isna().all()
    frame.loc[end:, "meter"] = -10000
    pd.testing.assert_series_equal(prefix, study.draw_score(frame).iloc[:end])


def test_confirmation_and_sensor_gate(study):
    start = pd.Timestamp("2034-04-08T00:00Z")
    times = pd.date_range(start, periods=10, freq="15min")
    frame = pd.DataFrame(
        dict(time=times, level=70.0, score=1.0, eligible=True, votes=0, duty=0.0, draw_score=0.0)
    )
    meta = dict(
        scenario="ordinary", crossings=[], shift=start.isoformat(), divergence=start.isoformat()
    )

    def decisions(limit):
        run = next(study.candidate([(frame, meta, start)], limit))
        return study.score([run], None)["runs"][0]["alerts"]

    assert decisions(None) == [times[2].isoformat()]
    frame["score"] = 0.0
    frame["draw_score"] = 16.0
    frame["eligible"] = False
    assert not decisions(16)
    frame.loc[4:, "eligible"] = True
    assert decisions(16) == [times[4].isoformat()]
    assert not decisions(None)
