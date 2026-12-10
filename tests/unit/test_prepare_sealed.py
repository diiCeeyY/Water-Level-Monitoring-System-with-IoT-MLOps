import pandas as pd
import pytest

from wlm.validation.prepare_sealed import retain_evaluation_window


def test_retain_evaluation_window_includes_boundary_sample_and_overlapping_events() -> None:
    context_start = pd.Timestamp("2026-09-06T00:00:00Z")
    test_start = pd.Timestamp("2026-09-14T00:00:00Z")
    test_end = pd.Timestamp("2026-09-29T00:00:00Z")
    measurements = pd.DataFrame(
        {
            "ts": [
                context_start - pd.Timedelta(minutes=1),
                context_start + pd.Timedelta(minutes=1),
                test_start,
                test_end - pd.Timedelta(minutes=1),
                test_end,
            ],
            "level": [80.0, 79.9, 70.0, 60.0, 59.9],
        }
    )
    events = pd.DataFrame(
        {
            "start_time": [
                test_start - pd.Timedelta(hours=2),
                test_start - pd.Timedelta(hours=1),
                test_end,
            ],
            "end_time": [
                test_start,
                test_start + pd.Timedelta(hours=1),
                test_end + pd.Timedelta(hours=1),
            ],
            "event_type": ["before", "overlaps", "after"],
        }
    )

    retained, labels = retain_evaluation_window(
        measurements,
        events,
        context_start=context_start,
        test_start=test_start,
        test_end=test_end,
    )

    assert retained["ts"].tolist() == [
        context_start - pd.Timedelta(minutes=1),
        context_start + pd.Timedelta(minutes=1),
        test_start,
        test_end - pd.Timedelta(minutes=1),
    ]
    assert labels["event_type"].tolist() == ["overlaps"]


def test_retain_evaluation_window_requires_a_preceding_boundary_sample() -> None:
    context_start = pd.Timestamp("2026-09-06T00:00:00Z")
    measurements = pd.DataFrame({"ts": [context_start + pd.Timedelta(minutes=1)], "level": [80.0]})
    events = pd.DataFrame(columns=["start_time", "end_time", "event_type"])

    with pytest.raises(ValueError, match="at or before context_start"):
        retain_evaluation_window(
            measurements,
            events,
            context_start=context_start,
            test_start=pd.Timestamp("2026-09-14T00:00:00Z"),
            test_end=pd.Timestamp("2026-09-29T00:00:00Z"),
        )
