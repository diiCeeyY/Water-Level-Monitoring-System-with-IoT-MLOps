"""Checks for the development-only 24h adjustment."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_calendar_band

    return study_calendar_band


def test_band_boundaries_and_guard(study):
    levels = np.array([15.0, 39.0, 59.99, 60.0, 69.99, 70.0, 80.0])
    old = np.full(len(levels), 80.0)
    mean = np.full(len(levels), 40.0)
    pred = study.adjust(levels, old, mean, 0.75)
    np.testing.assert_array_equal(pred, [80.0, 80.0, 80.0, 50.0, 50.0, 80.0, 80.0])
    np.testing.assert_array_equal(study.adjust(levels, old, mean, 0.0), old)
    with pytest.raises(ValueError):
        study.adjust(levels, old, mean, 1.1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_failures_and_adjacent_levels(study, sign):
    levels = np.tile([30.0, 55.0, 65.0, 70.0], 168)
    frame = pd.DataFrame(
        dict(
            seed=1,
            week=1,
            level=levels,
            naive=levels,
            original=50.0,
            l2=50.0 + 16 * sign,
            incumbent=np.where(levels < 40, 50.0, 60.0),
            target_level_24h=50.0,
        )
    )
    result = study.evaluate(frame, 1.0)
    adjusted = result["summary"]["adjusted"]
    assert adjusted["bias"] == 4 * sign
    assert adjusted["bias_pass"] == 0
    assert adjusted["high"] == int(sign > 0)
    assert adjusted["low"] == int(sign < 0)
    assert adjusted["low_mae"] == 0
    for band in ["55-60", "70-75"]:
        assert result["bands"][band]["adjusted"] == result["bands"][band]["original"]
