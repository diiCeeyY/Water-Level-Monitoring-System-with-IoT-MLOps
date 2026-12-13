"""Unit tests for first-run Compose bootstrap state decisions."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from wlm.bootstrap import (
    MODEL_NAMES,
    BootstrapStateError,
    choose_action,
    shift_seed_timestamps,
)


def test_empty_state_initializes():
    assert (
        choose_action(
            status=None,
            measurement_count=0,
            registered_model_names=set(),
            champion_model_names=set(),
        )
        == "initialize"
    )


def test_complete_existing_deployment_is_left_unchanged():
    assert (
        choose_action(
            status=None,
            measurement_count=50,
            registered_model_names=MODEL_NAMES,
            champion_model_names=MODEL_NAMES,
        )
        == "skip"
    )


def test_interrupted_bootstrap_resumes_even_with_partial_state():
    assert (
        choose_action(
            status="started",
            measurement_count=10,
            registered_model_names={"wlm-forecast-6h"},
            champion_model_names=set(),
        )
        == "initialize"
    )


def test_unmarked_partial_state_fails_without_mutating_data():
    with pytest.raises(BootstrapStateError, match="partially populated"):
        choose_action(
            status=None,
            measurement_count=10,
            registered_model_names={"wlm-forecast-6h"},
            champion_model_names=set(),
        )


def test_completed_but_incomplete_state_fails():
    with pytest.raises(BootstrapStateError, match="marked complete"):
        choose_action(
            status="complete",
            measurement_count=100,
            registered_model_names=MODEL_NAMES,
            champion_model_names={"wlm-forecast-6h"},
        )


def test_seed_data_is_shifted_to_a_current_15_minute_boundary():
    measurements = pd.DataFrame(
        {"ts": pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC")}
    )
    events = pd.DataFrame(
        {
            "start_time": [pd.Timestamp("2025-01-01 00:15", tz="UTC")],
            "end_time": [pd.Timestamp("2025-01-01 00:30", tz="UTC")],
        }
    )
    now = datetime(2026, 1, 1, 12, 8, tzinfo=timezone.utc)

    shifted_measurements, shifted_events = shift_seed_timestamps(measurements, events, now=now)

    shifted_times = pd.to_datetime(shifted_measurements["ts"], utc=True)
    assert shifted_times.max() == pd.Timestamp("2026-01-01 12:00", tz="UTC")
    assert shifted_times.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    assert shifted_events.loc[0, "start_time"] == pd.Timestamp("2026-01-01 11:45", tz="UTC")
