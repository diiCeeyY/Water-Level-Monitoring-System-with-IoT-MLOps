"""Check a simulated meter's placement, timing and handling of unavailable readings."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_outlet_meter

    return study_outlet_meter


@pytest.fixture
def draw():
    times = pd.date_range("2039-01-01", periods=250, freq="min", tz="UTC")
    # 60 L/h metered consumption plus 6 L/h leak before the meter.
    data = pd.DataFrame(
        dict(ts=times, volume_l=900.0 - 1.1 * np.arange(len(times)), sensor_ok=True, pump_on=False)
    )
    return data, pd.Series(np.arange(len(times), dtype=float), index=times)


def test_placement_and_matched_draw(study, draw):
    data, counter = draw
    times = data.ts.iloc[150:180]
    result = study.rates(data, counter, times)
    np.testing.assert_allclose(result, 6.0, atol=1e-8)
    # Same tank readings when the leak is downstream of the meter.
    np.testing.assert_allclose(study.rates(data, counter * 1.1, times), 0.0, atol=1e-8)


def test_gap_or_refill_masks_evidence(study, draw):
    data, counter = draw
    data.loc[140, "pump_on"] = True
    counter.iloc[200] = np.nan
    result = study.rates(data, counter, data.ts.iloc[[150, 170, 200]])
    assert result.iloc[0].isna().all()
    assert result.fast.iloc[1] == pytest.approx(6.0) and pd.isna(result.slow_rate.iloc[1])
    assert result.iloc[2].isna().all()


def test_counter_only_uses_completed_intervals(study):
    draw = pd.Series(np.zeros(1440))
    draw.iloc[600] = 10
    meter = study.totalizer(draw, 921000)
    assert meter.iloc[:601].dropna().eq(0).all()
    assert meter.iloc[601:].dropna().between(9, 11).all()
    assert meter.isna().sum() >= 12
    pd.testing.assert_series_equal(meter, study.totalizer(draw, 921000))


def test_future_measurements_do_not_change_rates(study, draw):
    data, counter = draw
    times = data.ts.iloc[150:180]
    expected = study.rates(data.iloc[:180], counter.iloc[:180], times)
    counter.iloc[180:] = 99999.0
    data.loc[180:, "volume_l"] = 0.0
    pd.testing.assert_frame_equal(expected, study.rates(data, counter, times))


def test_sensor_fault_blocks_high_residual(study):
    f = pd.DataFrame(
        dict(
            current=["sensor_frozen", "normal", "normal", "normal"],
            outlet_fast=[100.0, 25.0, 0.0, np.nan],
            outlet_slow=[10.0, 0.0, 3.5, np.nan],
        )
    )
    assert study.detect(f, "outlet", 25.0, 3.5).tolist() == [False, True, True, False]
