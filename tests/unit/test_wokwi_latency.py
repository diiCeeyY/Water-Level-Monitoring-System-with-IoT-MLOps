"""Acceptance boundaries for the Wokwi latency capture."""

from datetime import datetime, timezone

import pytest
from tools.measure_wokwi_latency import summarize


@pytest.mark.parametrize(
    ("sequences", "latency", "passed"),
    [
        (range(342), 1.999, True),
        (range(341), 0.5, False),
        (range(360), 2.0, False),
        (range(360), -0.1, False),
        (list(range(181)) + list(range(182, 360)), 0.5, False),
    ],
)
def test_wokwi_original_limits(sequences, latency, passed):
    result = summarize(
        [(seq, latency) for seq in sequences],
        datetime(2026, 12, 13, tzinfo=timezone.utc),
        "tank-01",
    )
    assert result["passed"] is passed
    assert result["window"]["duration_seconds"] == 1800
