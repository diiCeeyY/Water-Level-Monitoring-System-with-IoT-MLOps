from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Mapping

from sqlalchemy import Connection, Engine, text

from wlm.alerts.rules import AlertCandidate, AlertPolicy
from wlm.alerts.telegram import TelegramConfig, TelegramDeliveryError, TelegramSender

logger = logging.getLogger(__name__)
_telegram_disabled_warning_emitted = False


@dataclass(frozen=True)
class AlertTransitionPlan:
    create: tuple[AlertCandidate, ...]
    resolve_ids: tuple[int, ...]


def plan_transitions(
    candidates: list[AlertCandidate],
    active_alerts: Mapping[str, int],
    last_alert_at: Mapping[str, datetime],
    rearmed_types: set[str],
    cooldowns_hours: Mapping[str, float],
    now: datetime,
) -> AlertTransitionPlan:
    create: list[AlertCandidate] = []
    resolve_ids = tuple(
        alert_id for alert_type, alert_id in active_alerts.items() if alert_type in rearmed_types
    )
    active_types = set(active_alerts)
    for candidate in candidates:
        alert_type = candidate.alert_type
        if alert_type in active_types:
            continue
        last_time = last_alert_at.get(alert_type)
        cooldown = timedelta(hours=float(cooldowns_hours.get(alert_type, 0.0)))
        if last_time is not None and now - last_time < cooldown:
            continue
        create.append(candidate)
    return AlertTransitionPlan(tuple(create), resolve_ids)


def persist_alert_transitions(
    engine: Engine | Connection,
    *,
    device_id: str,
    candidates: list[AlertCandidate],
    rearmed_types: set[str],
    policy: AlertPolicy,
    event_time: datetime,
    decision_time: datetime | None = None,
    forecast_issue_time: datetime | None = None,
) -> list[int]:
    now = event_time if event_time.tzinfo else event_time.replace(tzinfo=timezone.utc)
    decided_at = decision_time or datetime.now(timezone.utc)
    decided_at = (
        decided_at.replace(tzinfo=timezone.utc)
        if decided_at.tzinfo is None
        else decided_at.astimezone(timezone.utc)
    )
    # The forecast worker owns the transaction. Standalone callers supply an Engine.
    context = nullcontext(engine) if isinstance(engine, Connection) else engine.begin()
    with context as connection:
        active_rows = connection.execute(
            text(
                """
                SELECT id, alert_type FROM alerts
                WHERE device_id = :device_id AND resolved_at IS NULL
                ORDER BY id DESC FOR UPDATE
                """
            ),
            {"device_id": device_id},
        ).mappings()
        active_alerts: dict[str, int] = {}
        for row in active_rows:
            alert_type = _canonical_alert_type(row["alert_type"])
            active_alerts.setdefault(alert_type, int(row["id"]))
        last_rows = connection.execute(
            text(
                """
                SELECT alert_type, time FROM alerts
                WHERE device_id = :device_id
                ORDER BY time DESC LIMIT 1000
                """
            ),
            {"device_id": device_id},
        ).mappings()
        last_alert_at: dict[str, datetime] = {}
        for row in last_rows:
            alert_type = _canonical_alert_type(row["alert_type"])
            if alert_type not in last_alert_at:
                last_alert_at[alert_type] = row["time"]
        plan = plan_transitions(
            candidates,
            active_alerts,
            last_alert_at,
            rearmed_types,
            policy.cooldowns_hours,
            now,
        )

        for alert_id in plan.resolve_ids:
            connection.execute(
                text("UPDATE alerts SET resolved_at = :time WHERE id = :id"),
                {"time": now, "id": alert_id},
            )

        inserted_ids: list[int] = []
        inserted_alert_types: list[str] = []
        for candidate in plan.create:
            result = connection.execute(
                text(
                    """
                    INSERT INTO alerts (time, device_id, alert_type, severity, message, payload)
                    VALUES (
                        :time, :device_id, :alert_type, :severity, :message,
                        CAST(:payload AS JSONB)
                    )
                    RETURNING id
                    """
                ),
                {
                    "time": now,
                    "device_id": device_id,
                    "alert_type": candidate.alert_type,
                    "severity": candidate.severity,
                    "message": candidate.message,
                    "payload": json.dumps(candidate.payload),
                },
            )
            alert_id = int(result.scalar_one())
            inserted_ids.append(alert_id)
            inserted_alert_types.append(candidate.alert_type)

    for alert_id, alert_type in zip(inserted_ids, inserted_alert_types, strict=True):
        if forecast_issue_time is not None:
            issue_time = (
                forecast_issue_time.replace(tzinfo=timezone.utc)
                if forecast_issue_time.tzinfo is None
                else forecast_issue_time.astimezone(timezone.utc)
            )
            logger.info(
                "alert_decision alert_id=%s alert_type=%s forecast_issue_time_utc=%s "
                "decision_time_utc=%s",
                alert_id,
                alert_type,
                issue_time.isoformat(),
                decided_at.isoformat(),
            )
        else:
            logger.info(
                "alert_created alert_id=%s alert_type=%s decision_time_utc=%s",
                alert_id,
                alert_type,
                decided_at.isoformat(),
            )
    return inserted_ids


def dispatch_pending_alerts(engine: Engine) -> int:
    global _telegram_disabled_warning_emitted
    config = TelegramConfig.from_environment()
    if not config.enabled:
        if config.incomplete and not _telegram_disabled_warning_emitted:
            logger.warning(
                "Telegram is disabled or not fully configured; persisted alerts remain pending."
            )
            _telegram_disabled_warning_emitted = True
        return 0
    if config.incomplete:
        logger.error(
            "TELEGRAM_ENABLED is true but the Telegram bot token or chat ID is missing/placeholder."
        )
        return 0

    with engine.connect() as connection:
        if connection.dialect.name != "postgresql":
            return _dispatch_queue(connection, config)

        # Prediction, watchdog and monitoring jobs may overlap across processes.
        # Keep a session lock across per-message commits without holding row locks
        # or an open transaction while waiting for Telegram.
        key = {"key": 0x574C4D44495350}  # WLM dispatch queue
        try:
            acquired = connection.scalar(text("SELECT pg_try_advisory_lock(:key)"), key)
        except BaseException:
            # The server may have granted the lock before the client was interrupted.
            connection.invalidate()
            raise
        if not acquired:
            return 0
        try:
            connection.commit()
            return _dispatch_queue(connection, config)
        finally:
            try:
                connection.rollback()
                if not connection.invalidated:
                    connection.execute(text("SELECT pg_advisory_unlock(:key)"), key)
            except BaseException:
                # Never put a potentially locked session back into the pool.
                connection.invalidate()
                raise


def _dispatch_queue(connection: Connection, config: TelegramConfig) -> int:
    pending = (
        connection.execute(
            text(
                """
                SELECT id, time, device_id, alert_type, severity, message
                FROM alerts WHERE notified = FALSE AND resolved_at IS NULL
                ORDER BY id LIMIT 20
                """
            )
        )
        .mappings()
        .all()
    )
    connection.commit()
    if not pending:
        return 0

    if len(pending) > 5:
        batch = pending[:10]
        try:
            with TelegramSender(config) as sender:
                message_id = sender.send_message(format_alert_digest(batch))
        except TelegramDeliveryError as exc:
            logger.error("Telegram alert digest delivery failed: %s", exc)
            return 0
        logger.info(
            "telegram_api_ack alert_ids=%s telegram_message_id=%s api_ack_time_utc=%s",
            [int(row["id"]) for row in batch],
            message_id,
            datetime.now(timezone.utc).isoformat(),
        )
        with connection.begin():
            for row in batch:
                connection.execute(
                    text(
                        """
                        UPDATE alerts
                        SET notified = TRUE, telegram_message_id = :message_id
                        WHERE id = :id AND notified = FALSE
                        """
                    ),
                    {"message_id": message_id, "id": row["id"]},
                )
        return len(batch)

    sent = 0
    with TelegramSender(config) as sender:
        for row in pending:
            try:
                message_id = sender.send_message(
                    format_alert_message(
                        row["alert_type"],
                        row["severity"],
                        row["device_id"],
                        row["message"],
                    )
                )
            except TelegramDeliveryError as exc:
                logger.error("Telegram delivery failed for alert %s: %s", row["id"], exc)
                continue
            logger.info(
                "telegram_api_ack alert_id=%s telegram_message_id=%s api_ack_time_utc=%s",
                int(row["id"]),
                message_id,
                datetime.now(timezone.utc).isoformat(),
            )
            with connection.begin():
                connection.execute(
                    text(
                        """
                        UPDATE alerts
                        SET notified = TRUE, telegram_message_id = :message_id
                        WHERE id = :id AND notified = FALSE
                        """
                    ),
                    {"message_id": message_id, "id": row["id"]},
                )
            sent += 1
    return sent


def format_alert_message(alert_type: str, severity: str, device_id: str, message: str) -> str:
    icon = {"critical": "🔴", "warning": "🟠", "info": "ℹ️"}.get(severity, "ℹ️")
    label = alert_type.replace("_", " ")
    return f"{icon} {label} · {device_id}\n{message}"


def format_alert_digest(alerts: list[Mapping[str, object]]) -> str:
    messages = []
    for alert in alerts:
        message = format_alert_message(
            str(alert["alert_type"]),
            str(alert["severity"]),
            str(alert["device_id"]),
            str(alert["message"]),
        )
        messages.append(message if len(message) <= 350 else f"{message[:347]}...")
    return f"🚨 {len(messages)} water-level alerts\n\n" + "\n\n".join(messages)


def _canonical_alert_type(alert_type: str) -> str:
    return alert_type.upper()
