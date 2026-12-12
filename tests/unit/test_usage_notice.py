"""Causality, notice handling and physical limits in the offline study."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_usage_notice

    return study_usage_notice


@pytest.fixture
def frame():
    times = pd.date_range("2041-04-01T00:00Z", periods=770, freq="15min")
    return pd.DataFrame(
        dict(time=times, meter=np.arange(len(times)) * 4.0, eligible=True, level=60.0, pump=0.0)
    )


def notice(data):
    return dict(
        received=data.time.iloc[672].isoformat(),
        start=data.time.iloc[696].isoformat(),
        daily_liters=12000.0,
    )


def test_vote_uses_only_past_and_present(study, frame):
    plan = notice(frame)
    votes = study.notice_signal(frame, plan)
    assert votes.sum() == votes.iloc[672] == 7
    frame.loc[673:, "meter"] = np.nan
    frame.loc[673:, "level"] = 0.0
    pd.testing.assert_series_equal(votes, study.notice_signal(frame, plan))
    assert study.risk_votes(frame.iloc[:672], plan) == 0


def test_absent_cancelled_and_invalid_notices(study, frame):
    plan = notice(frame)
    assert not study.notice_signal(frame, None).any()
    cancelled = dict(plan, cancelled=plan["received"])
    assert not study.notice_signal(frame, cancelled).any()
    cancelled["cancelled"] = frame.time.iloc[673].isoformat()
    assert study.notice_signal(frame, cancelled).sum() == 7
    frame.loc[672, "eligible"] = False
    assert not study.notice_signal(frame, plan).any()


def test_ordinary_demand_and_critical_state_have_no_vote(study, frame):
    plan = notice(frame)
    assert not study.notice_signal(frame, dict(plan, daily_liters=300)).any()
    frame.loc[672, "level"] = 15.0
    assert not study.notice_signal(frame, plan).any()


def test_notice_never_acts_before_receipt(study, frame):
    plan = notice(frame)
    plan["received"] = (frame.time.iloc[700] + pd.Timedelta(minutes=1)).isoformat()
    scores = study.notice_signal(frame, plan)
    assert scores.sum() == scores.iloc[701] == 7
