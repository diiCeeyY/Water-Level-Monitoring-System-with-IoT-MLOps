from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, text

from wlm.alerts.engine import (
    dispatch_pending_alerts,
    format_alert_digest,
    persist_alert_transitions,
    plan_transitions,
)
from wlm.alerts.rules import AlertCandidate, AlertPolicy


def _candidate(alert_type: str = "LEVEL_WARNING") -> AlertCandidate:
    return AlertCandidate(alert_type, "warning", "Low level.", {"device_id": "tank-01"})


def test_active_alert_is_not_duplicated_and_resolves_after_rearm():
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)

    plan = plan_transitions(
        [_candidate()],
        {"LEVEL_WARNING": 42},
        {"LEVEL_WARNING": now - timedelta(hours=5)},
        {"LEVEL_WARNING"},
        {"LEVEL_WARNING": 3},
        now,
    )

    assert plan.create == ()
    assert plan.resolve_ids == (42,)


def test_cooldown_prevents_realert_after_rearm():
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)

    plan = plan_transitions(
        [_candidate()],
        {},
        {"LEVEL_WARNING": now - timedelta(hours=1)},
        set(),
        {"LEVEL_WARNING": 3},
        now,
    )

    assert plan.create == ()
    assert plan.resolve_ids == ()


def test_candidate_is_created_after_cooldown_expires():
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    candidate = _candidate()

    plan = plan_transitions(
        [candidate],
        {},
        {"LEVEL_WARNING": now - timedelta(hours=4)},
        set(),
        {"LEVEL_WARNING": 3},
        now,
    )

    assert plan.create == (candidate,)


def test_alert_digest_includes_each_pending_alert():
    digest = format_alert_digest(
        [
            {
                "alert_type": "LEVEL_CRITICAL",
                "severity": "critical",
                "device_id": "tank-01",
                "message": "Tank is low.",
            },
            {
                "alert_type": "DEVICE_OFFLINE",
                "severity": "warning",
                "device_id": "tank-01",
                "message": "No live telemetry.",
            },
        ]
    )

    assert "2 water-level alerts" in digest
    assert "LEVEL CRITICAL" in digest
    assert "DEVICE OFFLINE" in digest


def test_persisted_forecast_alert_logs_issue_and_decision_times(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="wlm.alerts.engine")

    class Result:
        def __init__(self, *, mappings=None, scalar=None):
            self._mappings = mappings
            self._scalar = scalar

        def mappings(self):
            return self._mappings

        def scalar_one(self):
            return self._scalar

    class Connection:
        def __init__(self):
            self.results = iter(
                [
                    Result(mappings=[]),
                    Result(mappings=[]),
                    Result(scalar=42),
                ]
            )

        def execute(self, *_args, **_kwargs):
            return next(self.results)

    class Transaction:
        def __init__(self, connection):
            self.connection = connection

        def __enter__(self):
            return self.connection

        def __exit__(self, *_args):
            return False

    engine = create_engine("sqlite://")
    monkeypatch.setattr(engine, "begin", lambda: Transaction(Connection()))
    issue_time = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)
    decision_time = issue_time + timedelta(seconds=2)
    ids = persist_alert_transitions(
        engine,
        device_id="tank-01",
        candidates=[_candidate("LEVEL_LOW_PREDICTED")],
        rearmed_types=set(),
        policy=AlertPolicy(1000.0, {}, {}),
        event_time=issue_time,
        decision_time=decision_time,
        forecast_issue_time=issue_time,
    )

    assert ids == [42]
    assert (
        "alert_decision alert_id=42 alert_type=LEVEL_LOW_PREDICTED "
        "forecast_issue_time_utc=2026-12-11T00:00:00+00:00 "
        "decision_time_utc=2026-12-11T00:00:02+00:00"
    ) in caplog.text


def test_dispatch_logs_telegram_api_ack_for_alert_id(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="wlm.alerts.engine")
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE alerts (
                    id INTEGER PRIMARY KEY,
                    time TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    notified BOOLEAN NOT NULL DEFAULT FALSE,
                    resolved_at TEXT,
                    telegram_message_id BIGINT
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO alerts (
                    id, time, device_id, alert_type, severity, message
                ) VALUES (73, '2026-12-11T00:00:00+00:00', 'tank-01',
                          'LEVEL_LOW_PREDICTED', 'critical', 'Predicted low.')
                """
            )
        )

    class FakeSender:
        def __init__(self, _config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def send_message(self, _message):
            return 88

    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "test-chat")
    monkeypatch.setattr("wlm.alerts.engine.TelegramSender", FakeSender)

    assert dispatch_pending_alerts(engine) == 1
    assert "telegram_api_ack alert_id=73 telegram_message_id=88 api_ack_time_utc=" in caplog.text
    assert "test-token" not in caplog.text
    with engine.connect() as connection:
        notified, message_id = connection.execute(
            text("SELECT notified, telegram_message_id FROM alerts WHERE id = 73")
        ).one()
    assert notified
    assert message_id == 88
