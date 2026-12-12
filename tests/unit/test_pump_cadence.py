"""Tests of causal pump diagnosis and two-step confirmation on offset grids."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_pump_cadence

    return study_pump_cadence


@pytest.mark.parametrize("offset", [0, 5, 10])
def test_shifted_grid_preserves_trailing_quarter_hour(study, offset):
    t = pd.date_range("2043-01-01", periods=100, freq="min", tz="UTC")
    raw = pd.DataFrame(
        dict(
            ts=t,
            device_id="tank-01",
            level_pct=np.arange(100),
            volume_l=600.0,
            sensor_ok=True,
            pump_on=False,
        )
    )
    cutoff = t[60 + offset]
    row = study.shifted_grid(raw, offset).set_index("time").loc[cutoff]
    assert row.valid_count == 15
    assert row.level == 60 + offset - 7
    raw.loc[raw.ts > cutoff, "level_pct"] = 0.0
    pd.testing.assert_series_equal(
        row, study.shifted_grid(raw, offset).set_index("time").loc[cutoff]
    )


def test_faster_checks_still_require_two_dry_observations(study, monkeypatch):
    t = pd.date_range("2043-01-01", periods=24, freq="5min", tz="UTC")
    frame = pd.DataFrame(
        dict(time=t, level=30.0, volume_l=350.0, dry=False, point=False, missing=True, safe=True)
    )
    frame.loc[[12, 15, 16], "dry"] = True
    policy = SimpleNamespace(
        thresholds={"pump_no_flow_confirmation_steps": 2, "predicted_warning_hours": 24}
    )
    monkeypatch.setattr(study.reference, "compute_a2_profile_based", lambda *args: 12.0)
    fast, _ = study.replay(frame, 5, policy, None)
    slow, _ = study.replay(frame, 15, policy, None)
    assert [a["time"] for a in fast] == [t[16]]
    assert [a["time"] for a in slow] == [t[15]]
    frame["missing"] = False
    assert not study.replay(frame, 5, policy, None)[0]
    frame["missing"] = True
    frame["safe"] = False
    assert not study.replay(frame, 5, policy, None)[0]
