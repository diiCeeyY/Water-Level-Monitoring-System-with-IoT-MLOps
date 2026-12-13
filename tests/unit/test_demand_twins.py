from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_demand_twins

    return study_demand_twins


@pytest.mark.parametrize("hours", [8, 12, 16, 24])
def test_projection_is_causal_and_in_liters(study, hours):
    times = pd.date_range("2040-01-01", periods=900, freq="15min", tz="UTC")
    grid = pd.DataFrame(
        dict(time=times, pump_frac=0.0, valid_frac=1.0, volume_l=1000.0 - np.arange(len(times)))
    )
    cutoff = 700
    grid.loc[cutoff + 1 :, "volume_l"] = 1e6
    assert study.project(grid, hours).iloc[cutoff] == pytest.approx(4 * hours)
    assert study.project(grid.iloc[: cutoff + 1], hours).iloc[-1] == pytest.approx(4 * hours)
    grid["pump_frac"] = 1.0
    assert study.project(grid, hours).isna().all()


def test_selection_requires_budget_and_prefers_fewer_false_alarms(study):
    table = {str(h): dict(timely=8, false=10, weekly=1.5) for h in study.OPTIONS}
    with pytest.raises(ValueError):
        study.choose(table)
    table["0"] = dict(timely=6, false=0, weekly=0.0)
    table["8"] = dict(timely=6, false=3, weekly=0.44)
    assert study.choose(table) == 0
    table["8"].update(timely=7)
    assert study.choose(table) == 8


def test_status_channel_requires_two_reports_and_predicted_shortfall(study):
    from study_supply_indicator import trigger

    down = pd.Series([False, True, True, True, False, True, True])
    reserve = pd.Series([100.0] * 6 + [0.0])
    expected = pd.Series([110.0, 110.0, 100.0, 90.0, 110.0, 110.0, 110.0])
    result = trigger(down, reserve, expected)
    assert result.tolist() == [False, False, True, False, False, False, False]
    assert trigger(down[:3], reserve[:3], expected[:3]).equals(result[:3])
