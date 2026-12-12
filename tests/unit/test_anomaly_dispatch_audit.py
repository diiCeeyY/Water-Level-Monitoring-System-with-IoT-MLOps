"""Boundary and alert-state checks for the offline anomaly replay."""

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import audit_anomaly_dispatch

    return audit_anomaly_dispatch


def replay(audit, labels):
    times = pd.date_range("2037-01-01T00:00Z", periods=len(labels), freq="15min")
    return list(audit.decisions(times, labels, audit.AlertPolicy.load()))


def test_requires_two_of_three_and_rearms_after_six_hours(audit):
    leak = "leak_suspected"
    labels = [leak, "normal", leak, leak] + ["normal"] * 25 + [leak, leak]
    actions = replay(audit, labels)
    assert [i for i, s in enumerate(actions) if "ANOMALY_LEAK" in s] == [2, 30]
    assert not any(replay(audit, [leak, "normal", "normal", leak]))


def test_sensor_recovery_still_respects_cooldown(audit):
    frozen = "sensor_frozen"
    actions = replay(audit, [frozen] + ["normal"] * 5 + [frozen] * 19)
    assert [i for i, s in enumerate(actions) if "SENSOR_FROZEN" in s] == [0, 24]


def test_preexisting_leak_vote_cannot_earn_credit(audit):
    times = pd.date_range("2037-01-04T00:00Z", periods=2688, freq="15min")
    f = pd.DataFrame(
        dict(
            time=times, api="normal", raw_flag=False, persistent_flag=False, min_flow=0.0, night=0.0
        )
    )
    f.loc[0:3, "api"] = "leak_suspected"
    events = [dict(kind="burst", start=times[1].isoformat(), end=times[5].isoformat())]
    result = audit.evaluate(f, events, "api", audit.AlertPolicy.load())
    assert result["starts"]["ANOMALY_LEAK"] == 1
    assert result["events"][0]["first_minutes"] is None
    assert result["events"][0]["decision_minutes"] is None


def test_delay_includes_onset_and_excludes_end(audit):
    times = pd.Series(pd.date_range("2037-01-01", periods=5, freq="15min", tz="UTC"))
    assert audit.first_delay(times, times.eq(times[0]), times[0], times[4]) == 0
    assert audit.first_delay(times, times.eq(times[4]), times[0], times[4]) is None
