"""Safety checks for the development-only recurring-crossing decision."""

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def warning(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_warning_history

    return study_warning_history


def test_votes_use_past_only_and_count_each_day_once(warning):
    now = pd.Timestamp("2029-01-11T00:00Z")
    h = warning.HOUR
    history = [now - 12 * h, now - 18 * h, now - 42 * h, now - 19 * h, now - 8 * 24 * h + 10 * h]
    times = [now, now + h]
    assert warning.history_votes(times, history, 12).tolist() == [2, 1]
    assert warning.history_votes(times, history + [now, now + 8 * h], 12).tolist() == [2, 1]
    with pytest.raises(ValueError):
        warning.history_votes(times, history, 24)


def test_distinct_warnings_have_inclusive_limits_and_cannot_be_reused(warning):
    now = pd.Timestamp("2029-01-11T00:00Z")
    h = warning.HOUR
    alerts = [{"time": now}]
    assert len(warning.distinct_matches(alerts, [now + 6 * h, now + 20 * h])) == 1
    assert len(warning.distinct_matches(alerts, [now + 24 * h])) == 1
    assert not warning.distinct_matches(alerts, [now + 5 * h, now + 25 * h])


def test_history_alone_cannot_override_quality_or_low_duty(warning):
    now = pd.Timestamp("2029-01-11T00:00Z")
    times = pd.date_range(now - 24 * warning.HOUR, now + 24 * warning.HOUR, freq="15min")
    frame = pd.DataFrame(dict(time=times, level=60.0, score=0.0, eligible=False, pump=1.0))
    meta = dict(
        seed=1,
        scenario="heavy",
        crossings=[(now + offset * warning.HOUR).isoformat() for offset in [-40, -16, 8]],
    )
    choice = {"hours": 12, "days": 2}
    assert not warning.evaluate_run(frame, meta, now, choice)["decisions"]
    frame["eligible"] = True
    frame["pump"] = 0.1
    assert not warning.evaluate_run(frame, meta, now, choice)["decisions"]
    frame["pump"] = 1.0
    run = warning.evaluate_run(frame, meta, now, choice)
    assert run["timely"] == 1 and run["crossings"] == 1
    assert run["decisions"][0]["v2_score"] == 0
    assert not warning.evaluate_run(frame, meta, now, None)["decisions"]
