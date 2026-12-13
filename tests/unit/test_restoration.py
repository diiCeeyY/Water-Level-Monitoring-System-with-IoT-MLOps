from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_restoration

    return study_restoration


def test_status_resets_and_notice_cannot_arrive_early(study):
    down = pd.Series([False, True, True, True, True, False, True, True, True])
    assert study.gate(down, 2, 12, 0.5).tolist() == [
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
    ]
    assert not study.gate(down, 2, 2, 0.5).any()
    assert not study.gate(down, 2, 36, 4).any()


def test_wrong_or_absent_notice_cannot_block_fallback(study):
    down = pd.Series([True] * 25)
    for estimate, latency in [(0, 0), (2, 0.5), (36, 4)]:
        assert study.gate(down, 2, estimate, latency).idxmax() == 8
    assert study.gate(down, 6, 36, 4).idxmax() == 16


def test_future_repair_does_not_change_prior_decisions(study):
    down = pd.Series([False] * 4 + [True] * 50)
    restored = down.copy()
    restored.iloc[15:] = False
    for estimate in (0, 2, 12, 36):
        a = study.gate(down, 4, estimate, 0.5)
        b = study.gate(restored, 4, estimate, 0.5)
        pd.testing.assert_series_equal(a[:15], b[:15])
        assert not b[15:].any()


def test_boundary_and_pre_onset_decisions(study):
    onset = pd.Timestamp("2046-01-10", tz="UTC")
    t = onset + 10 * study.H
    alerts = [
        dict(alert_type="LEVEL_LOW_PREDICTED", time=onset - study.H),
        dict(alert_type="LEVEL_LOW_PREDICTED", time=t - 6 * study.H),
    ]
    assert study.evaluate(alerts, onset, [t], [t])["leads"] == [360]
    assert study.evaluate(alerts[:1], onset, [t], [t])["leads"] == [None]
