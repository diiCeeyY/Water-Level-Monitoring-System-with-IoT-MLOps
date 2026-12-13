"""Physical interval boundaries and additive attribution for the 24h audit."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import audit_calendar_bias

    return audit_calendar_bias


def test_balance_includes_issue_minute_excludes_target_minute(audit):
    b = pd.DataFrame({"pump_inflow_l": np.zeros(1441), "consumption_l": np.ones(1441)})
    b.loc[[0, 1439, 1440], "pump_inflow_l"] = [1.0, 2.0, 4.0]
    totals = audit.horizon_flows(b)
    assert totals.iloc[0].tolist() == [3.0, 1440.0]
    assert totals.iloc[1].tolist() == [6.0, 1440.0]
    assert totals.iloc[2].isna().all()


def test_band_contribution_and_flow_share(audit):
    f = pd.DataFrame(
        dict(
            level=[60.0, 69.9, 70.0, 100.0],
            error=[40.0, -2.0, -3.0, -1.0],
            adjustment=[0.0] * 4,
            pump=[0.0, 40.0, 40.0, 0.0],
        )
    )
    bands = audit.level_bands(f)
    b = bands["60-70"]
    assert b["n"] == 2 and b["pump_share"] == 0.5
    assert b["bias"] == 19 and b["contribution"] == 9.5
    assert b["by_flow"]["no_pump"]["contribution"] == 20
    assert bands["70-80"]["n"] == 1 and bands["80plus"]["n"] == 1


def test_guard_effect_and_signed_contributions_use_all_origins(audit):
    f = pd.DataFrame(
        dict(error=[5.0, -1.0, 2.0], adjustment=[1.0, 0.0, 0.0], group=["a", "a", "b"])
    )
    rows = audit.breakdown(f, f.group)
    assert rows["a"]["bias"] == 2
    assert rows["a"]["contribution"] == pytest.approx(4 / 3)
    assert rows["a"]["adjustment"] == pytest.approx(1 / 3)
