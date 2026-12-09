from __future__ import annotations

from datetime import datetime, timedelta, timezone

from wlm.alerts.engine import format_alert_digest, plan_transitions
from wlm.alerts.rules import AlertCandidate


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
