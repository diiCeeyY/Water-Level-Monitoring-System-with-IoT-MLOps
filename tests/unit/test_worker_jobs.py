from __future__ import annotations

from datetime import datetime, timezone

from wlm.worker.jobs import due_data_times


def test_due_data_times_bootstraps_at_latest_complete_tick():
    latest = datetime(2026, 11, 14, 17, 57, tzinfo=timezone.utc)

    assert due_data_times(latest, None) == [datetime(2026, 11, 14, 17, 45, tzinfo=timezone.utc)]


def test_due_data_times_catches_up_each_quarter_hour():
    last_forecast = datetime(2026, 11, 14, 17, 0, tzinfo=timezone.utc)
    latest = datetime(2026, 11, 14, 17, 57, tzinfo=timezone.utc)

    assert due_data_times(latest, last_forecast) == [
        datetime(2026, 11, 14, 17, 15, tzinfo=timezone.utc),
        datetime(2026, 11, 14, 17, 30, tzinfo=timezone.utc),
        datetime(2026, 11, 14, 17, 45, tzinfo=timezone.utc),
    ]


def test_due_data_times_returns_empty_when_current_tick_was_processed():
    last_forecast = datetime(2026, 11, 14, 17, 45, tzinfo=timezone.utc)
    latest = datetime(2026, 11, 14, 17, 59, tzinfo=timezone.utc)

    assert due_data_times(latest, last_forecast) == []


def test_due_data_times_skips_backlog_older_than_24_hours():
    last_forecast = datetime(2026, 11, 14, 18, 0, tzinfo=timezone.utc)
    latest = datetime(2026, 12, 7, 23, 1, tzinfo=timezone.utc)

    assert due_data_times(latest, last_forecast) == [
        datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc)
    ]


def test_due_data_times_reprocesses_latest_tick_if_autonomy_is_missing():
    last_forecast = datetime(2026, 11, 14, 17, 45, tzinfo=timezone.utc)
    latest = datetime(2026, 11, 14, 17, 57, tzinfo=timezone.utc)

    assert due_data_times(latest, last_forecast, last_tick_has_autonomy=False) == [
        datetime(2026, 11, 14, 17, 45, tzinfo=timezone.utc)
    ]
