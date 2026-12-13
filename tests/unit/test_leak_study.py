"""Check timing, event matching and telemetry isolation in the offline study."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_leak_timing

    return study_leak_timing


def test_trailing_only_and_pump_mask(study):
    ts = pd.date_range("2028-01-01", periods=365, freq="min", tz="UTC")
    raw = pd.DataFrame(
        dict(
            ts=ts,
            device_id="tank",
            sensor_ok=True,
            pump_on=False,
            volume_l=900.0 - np.arange(len(ts)),
        )
    )
    before = study.trailing_features(raw.iloc[:361], ts[[360]])
    assert before.at[0, "burst_usable"]
    assert before.at[0, "burst_10_0.5"] == 10
    raw.loc[361:, "volume_l"] = 0
    pd.testing.assert_frame_equal(before, study.trailing_features(raw, ts[[360]]))
    raw.loc[340:, "pump_on"] = True
    assert not study.trailing_features(raw, ts[[360]]).at[0, "burst_usable"]
    raw.loc[0, "device_id"] = "second tank"
    with pytest.raises(ValueError):
        study.trailing_features(raw, ts[[360]])


def test_confirmation_and_episode_count(study):
    flags = np.array([True, False, True, False, False, True, True])
    assert study.confirmation(flags).tolist() == [False, False, True, False, False, False, True]
    assert study.episodes(flags) == 3


def test_no_credit_for_existing_alert_and_sensor_fault_wins(study):
    ts = pd.date_range("2028-01-01", periods=7, freq="15min", tz="UTC")
    frame = pd.DataFrame(
        dict(
            time=ts,
            current=["leak_suspected"] * 3 + ["sensor_frozen"] + ["normal"] * 3,
            old_burst=False,
            old_slow=False,
            slow=0.0,
            burst=1.0,
            seed=1,
            control=False,
        )
    )
    events = [dict(kind="burst", seed=1, start=ts[1].isoformat(), end=ts[6].isoformat())]
    out = study.compare(frame, events, {"burst": 0.5, "slow": 0.5})
    first = {row["variant"]: row for row in out["events"]}
    assert first["current"]["delay"] is None
    assert first["revised"]["delay"] == 45
    # The earlier confirmation remains active via overlapping votes.
    assert first["revised"]["confirmed_delay"] is None
    frame.loc[:2, "current"] = "normal"
    frame.loc[:2, "burst"] = 0.0
    clean = study.compare(frame, events, {"burst": 0.5, "slow": 0.5})
    assert clean["events"][-1]["confirmed_delay"] == 60
