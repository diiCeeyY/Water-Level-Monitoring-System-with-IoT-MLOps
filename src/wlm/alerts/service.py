from __future__ import annotations

import logging
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from sqlalchemy import Connection, Engine, text

from wlm.alerts.engine import persist_alert_transitions
from wlm.alerts.rules import (
    AlertCandidate,
    AlertPolicy,
    AlertSignal,
    evaluate_alerts,
    rearmed_alert_types,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _policy() -> AlertPolicy:
    return AlertPolicy.load()


def process_forecast_alerts(
    engine: Engine | Connection,
    *,
    device_id: str,
    as_of: datetime,
    forecast: dict,
) -> int:
    policy = _policy()
    signal = _load_signal(engine, device_id, as_of, forecast, policy)
    candidates = evaluate_alerts(signal, policy)
    rearmed = rearmed_alert_types(signal, policy)
    decision_time = datetime.now(timezone.utc)
    alert_ids = persist_alert_transitions(
        engine,
        device_id=device_id,
        candidates=candidates,
        rearmed_types=rearmed,
        policy=policy,
        event_time=as_of,
        decision_time=decision_time,
        forecast_issue_time=as_of,
    )
    if alert_ids:
        logger.info("Created %d alert(s) for %s", len(alert_ids), device_id)
    return len(alert_ids)


def process_sensor_fault(
    engine: Engine | Connection, device_id: str, as_of: datetime, anomaly: dict
) -> None:
    """Deliver sensor alarms even when no trustworthy forecast can be issued."""
    policy = _policy()
    diagnosis = anomaly["diagnosis"]
    if not diagnosis.startswith("sensor_"):
        diagnosis = "sensor_invalid"
    signal = AlertSignal(
        device_id=device_id,
        level_pct=float("nan"),
        volume_l=float("nan"),
        autonomy_profile_h=float("inf"),
        forecast_eta_h=None,
        forecast_6h_pct=float("nan"),
        forecast_24h_pct=float("nan"),
        low_confidence=True,
        diagnoses=(diagnosis,),
        sensor_spikes_1h=int(anomaly["features"].get("spikes_1h", 0)),
    )
    candidates = [a for a in evaluate_alerts(signal, policy) if a.alert_type.startswith("SENSOR_")]
    persist_alert_transitions(
        engine,
        device_id=device_id,
        candidates=candidates,
        rearmed_types=set(),
        policy=policy,
        event_time=as_of,
        decision_time=datetime.now(timezone.utc),
        forecast_issue_time=None,
    )


def process_device_offline_alert(
    engine: Engine,
    *,
    device_id: str,
    last_data_time: datetime | None,
    offline: bool,
    now: datetime | None = None,
) -> int:
    policy = _policy()
    event_time = now or datetime.now(timezone.utc)
    candidate = AlertCandidate(
        alert_type="DEVICE_OFFLINE",
        severity="warning",
        message="No live telemetry has been received for more than five minutes.",
        payload={"device_id": device_id},
    )
    alert_ids = persist_alert_transitions(
        engine,
        device_id=device_id,
        candidates=[candidate] if offline else [],
        rearmed_types=set() if offline else {"DEVICE_OFFLINE"},
        policy=policy,
        event_time=event_time,
    )
    if alert_ids:
        logger.warning(
            "Live telemetry for %s is offline (last event time: %s)", device_id, last_data_time
        )
    return len(alert_ids)


def _load_signal(
    engine: Engine | Connection,
    device_id: str,
    as_of: datetime,
    forecast: dict,
    policy: AlertPolicy,
) -> AlertSignal:
    # Read the predictions just written by the worker in its open transaction.
    context = nullcontext(engine) if isinstance(engine, Connection) else engine.connect()
    with context as connection:
        measurement = (
            connection.execute(
                text(
                    """
                SELECT level_pct, volume_l
                FROM measurements
                WHERE device_id = :device_id AND time <= :as_of AND sensor_ok
                ORDER BY time DESC LIMIT 1
                """
                ),
                {"device_id": device_id, "as_of": as_of},
            )
            .mappings()
            .one_or_none()
        )
        history = (
            connection.execute(
                text(
                    """
                SELECT time, diagnosis, features FROM anomaly_scores
                WHERE device_id = :device_id
                  AND time <= :as_of
                  AND time >= :history_start
                ORDER BY time DESC LIMIT 40
                """
                ),
                {
                    "device_id": device_id,
                    "as_of": as_of,
                    "history_start": as_of - timedelta(hours=7),
                },
            )
            .mappings()
            .all()
        )
        recent_forecasts = (
            connection.execute(
                text(
                    """
                SELECT made_at, COUNT(DISTINCT horizon_h) AS horizons,
                       min(pred_level_pct) AS min_level
                FROM forecasts
                WHERE device_id = :device_id
                  AND made_at <= :as_of
                  AND horizon_h IN (6, 24)
                GROUP BY made_at ORDER BY made_at DESC LIMIT 2
                """
                ),
                {"device_id": device_id, "as_of": as_of},
            )
            .mappings()
            .all()
        )
        pump_window = (
            connection.execute(
                text(
                    """
                SELECT
                  (SELECT level_pct FROM measurements
                   WHERE device_id = :device_id AND time > :window_start
                     AND time <= :as_of AND sensor_ok ORDER BY time ASC LIMIT 1) AS first_level,
                  (SELECT level_pct FROM measurements
                   WHERE device_id = :device_id AND time > :window_start
                     AND time <= :as_of AND sensor_ok ORDER BY time DESC LIMIT 1) AS last_level,
                  COALESCE(bool_or(pump_on), FALSE) AS pump_seen
                FROM measurements
                WHERE device_id = :device_id AND time > :window_start
                  AND time <= :as_of AND sensor_ok
                """
                ),
                {
                    "device_id": device_id,
                    "window_start": as_of - timedelta(minutes=15),
                    "as_of": as_of,
                },
            )
            .mappings()
            .one()
        )

    level = float(
        measurement["level_pct"] if measurement is not None else forecast["level_now_pct"]
    )
    volume = float(
        measurement["volume_l"]
        if measurement is not None and measurement["volume_l"] is not None
        else policy.tank_capacity_l * level / 100
    )
    diagnoses = tuple(str(row["diagnosis"]) for row in history[:3])
    normal_streak = _consecutive_duration(history, as_of, lambda diagnosis: diagnosis == "normal")
    healthy_sensor_streak = _consecutive_duration(
        history, as_of, lambda diagnosis: not diagnosis.startswith("sensor_")
    )
    safe_forecast_streak = 0
    for row in recent_forecasts:
        if row["horizons"] != 2 or row["min_level"] <= policy.thresholds["level_critical_pct"]:
            break
        safe_forecast_streak += 1

    forecasts_by_horizon = {
        int(row["horizon_h"]): float(row["pred_level_pct"]) for row in forecast["forecasts"]
    }
    autonomy = forecast["autonomy"]
    data_quality = forecast["data_quality"]
    first_level = pump_window["first_level"]
    last_level = pump_window["last_level"]
    refill_recovered = (
        bool(pump_window["pump_seen"])
        and first_level is not None
        and last_level is not None
        and float(last_level) - float(first_level) >= 5
    )
    spikes_1h = sum(
        1
        for row in history
        if row["diagnosis"] == "sensor_spike" and row["time"] >= as_of - timedelta(hours=1)
    )
    features = (history[0].get("features") or {}) if history and history[0]["time"] == as_of else {}
    return AlertSignal(
        device_id=device_id,
        level_pct=level,
        volume_l=volume,
        autonomy_profile_h=float(autonomy["profile_h"]),
        autonomy_current_rate_h=float(autonomy["rate_h"]),
        forecast_eta_h=(
            float(autonomy["forecast_eta_h"]) if autonomy["forecast_eta_h"] is not None else None
        ),
        forecast_6h_pct=forecasts_by_horizon[6],
        forecast_24h_pct=forecasts_by_horizon[24],
        low_confidence=bool(data_quality["low_confidence"]),
        diagnoses=diagnoses,
        failed_pump_attempts=features.get("failed_pump_attempts"),
        recurring_low=autonomy.get("recurring_low", False),
        normal_streak_hours=normal_streak,
        healthy_sensor_streak_hours=healthy_sensor_streak,
        safe_forecast_streak=safe_forecast_streak,
        refill_recovered=refill_recovered,
        sensor_spikes_1h=int(features.get("spikes_1h", spikes_1h)),
    )


def _consecutive_duration(history, as_of: datetime, predicate) -> float:
    if not history or not predicate(str(history[0]["diagnosis"])):
        return 0.0
    oldest = history[0]["time"]
    for row in history[1:]:
        if not predicate(str(row["diagnosis"])):
            break
        oldest = row["time"]
    return max(0.0, (as_of - oldest).total_seconds() / 3600)
