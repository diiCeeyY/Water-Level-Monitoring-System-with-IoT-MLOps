"""Check paired replay timing and diagnosis boundaries."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_meter_cadence

    return study_meter_cadence


def test_future_diagnosis_is_unavailable(study):
    grid = pd.DataFrame(
        dict(
            time=pd.date_range("2040-01-01", periods=2, freq="15min", tz="UTC"),
            seed=1,
            current=["normal", "sensor_frozen"],
        )
    )
    dense = study.expand(grid)
    assert dense.current.tolist() == ["normal"] * 3 + ["sensor_frozen"] * 3
    assert dense.time.iloc[-1] == grid.time.iloc[-1] + pd.Timedelta(minutes=10)
    dense["outlet_fast"] = 50
    dense["outlet_slow"] = 0
    assert study.meter.detect(dense, "outlet", 25, 3.5).tolist() == [True] * 3 + [False] * 3


@pytest.mark.parametrize("minutes", [5, 15])
def test_confirmation_requires_two_votes_on_current_schedule(study, minutes):
    times = pd.Series(pd.date_range("2040-01-01", periods=7, freq=f"{minutes}min", tz="UTC"))
    mask = np.array([True, False, True, False, True, True, False])
    event = dict(start=times.iloc[2].isoformat(), end=times.iloc[6].isoformat())
    result = study.meter.tank.event_delay(times, mask, event)
    assert result["flag"] == 0
    # The prior vote at index zero already started a confirmation at index two.
    # Only a fresh confirmation inside the event can count.
    assert result["confirmation"] == 2 * minutes
