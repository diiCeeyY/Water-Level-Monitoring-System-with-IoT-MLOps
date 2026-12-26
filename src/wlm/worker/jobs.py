from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache

import httpx
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from wlm.alerts.engine import dispatch_pending_alerts, persist_alert_transitions
from wlm.alerts.rules import AlertPolicy, recurring_warning
from wlm.alerts.service import (
    process_device_offline_alert,
    process_forecast_alerts,
    process_sensor_fault,
)

logger = logging.getLogger(__name__)

PREDICTION_INTERVAL = pd.Timedelta(minutes=15)
MAX_CATCH_UP_AGE = pd.Timedelta(hours=24)


def due_data_times(
    latest_time: datetime,
    last_forecast_time: datetime | None,
    *,
    last_tick_has_autonomy: bool = True,
) -> list[pd.Timestamp]:
    """Return unprocessed ticks, limiting stale catch-up to the latest tick."""
    latest = pd.Timestamp(latest_time)
    latest = latest.tz_localize("UTC") if latest.tzinfo is None else latest.tz_convert("UTC")
    latest = latest.floor("15min")
    if last_forecast_time is None:
        return [latest]

    last = pd.Timestamp(last_forecast_time)
    last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
    if latest - last > MAX_CATCH_UP_AGE:
        logger.warning(
            "Forecast backlog from %s to %s exceeds 24 hours; processing latest tick only",
            last,
            latest,
        )
        return [latest]

    due = [] if last_tick_has_autonomy else [last]
    next_time = last + PREDICTION_INTERVAL

    while next_time <= latest:
        due.append(next_time)
        next_time += PREDICTION_INTERVAL
    return due


@lru_cache(maxsize=1)
def _engine() -> Engine:
    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("POSTGRES_PASSWORD must be set for worker database access.")
    database_url = URL.create(
        "postgresql+psycopg",
        username=os.environ.get("POSTGRES_USER", "wlm_ml"),
        password=password,
        host=os.environ.get("POSTGRES_HOST", "timescaledb"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        database=os.environ.get("POSTGRES_DB", "wlm"),
    )
    return create_engine(database_url, pool_pre_ping=True)


def predict_job() -> int:
    """Catch up predictions to the latest 15-minute data-time tick."""
    engine = _engine()
    device_id = os.environ.get("DEVICE_ID", "tank-01")
    api_base_url = os.environ.get("API_BASE_URL", "http://api:8000")

    with engine.connect() as connection:
        latest_time = connection.execute(
            text("SELECT max(time) FROM measurements WHERE device_id = :device_id"),
            {"device_id": device_id},
        ).scalar_one_or_none()
        last_forecast_time = connection.execute(
            text("""SELECT max(tick) FROM (
                SELECT max(made_at) AS tick FROM forecasts WHERE device_id = :device_id
                UNION ALL
                SELECT max(time) AS tick FROM monitoring_metrics WHERE device_id = :device_id
                    AND metric = 'forecast_warmup'
                UNION ALL
                SELECT max(time) AS tick FROM anomaly_scores WHERE device_id = :device_id
                    AND features->>'forecast_refused' = 'true'
                ) AS processed"""),
            {"device_id": device_id},
        ).scalar_one_or_none()
        last_tick_has_autonomy = (
            last_forecast_time is None
            or connection.execute(
                text(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM monitoring_metrics
                        WHERE device_id = :device_id
                          AND metric IN ('autonomy_rate_h', 'forecast_warmup')
                          AND time = :time
                    ) OR EXISTS (
                        SELECT 1 FROM anomaly_scores WHERE device_id = :device_id AND time = :time
                          AND features->>'forecast_refused' = 'true'
                    )
                    """
                ),
                {"device_id": device_id, "time": last_forecast_time},
            ).scalar_one()
        )

    if latest_time is None:
        logger.info("No measurements for %s; skipping predictions", device_id)
        return 0

    due_times = due_data_times(
        latest_time,
        last_forecast_time,
        last_tick_has_autonomy=last_tick_has_autonomy,
    )
    if not due_times:
        return 0

    processed = 0
    with httpx.Client(base_url=api_base_url, timeout=60.0) as client:
        for as_of in due_times:
            request = {"device_id": device_id, "as_of": as_of.isoformat()}
            forecast_response = client.post("/v1/forecast", json=request)
            detail = (
                forecast_response.json().get("detail")
                if forecast_response.status_code == 409
                else None
            )
            if isinstance(detail, dict) and detail.get("reason") == "missing_bucket":
                # A telemetry gap must not block later quarters in this batch.
                # Leave the gap vacant and advance only after a later tick is stored.
                logger.info("No telemetry for %s at %s", device_id, as_of)
                continue
            if isinstance(detail, dict) and detail.get("reason") == "insufficient_history":
                # An observed, repeated drawdown is actionable during the last
                # warm-up day. Never store it as a pair of model predictions.
                risk = detail.get("recurring_low") is True
                with engine.begin() as connection:
                    if risk:
                        persist_alert_transitions(
                            connection,
                            device_id=device_id,
                            candidates=[recurring_warning(device_id)],
                            rearmed_types=set(),
                            policy=AlertPolicy.load(),
                            event_time=as_of.to_pydatetime(),
                            forecast_issue_time=as_of.to_pydatetime(),
                        )
                    connection.execute(
                        text("""
                        INSERT INTO monitoring_metrics(time,device_id,metric,value)
                        VALUES (:tick,:device,'forecast_warmup',:risk)
                        ON CONFLICT (device_id,metric,time) DO NOTHING
                    """),
                        {"tick": as_of.to_pydatetime(), "device": device_id, "risk": float(risk)},
                    )
                processed += 1
                continue
            refused = isinstance(detail, dict) and detail.get("reason") == "sensor_fault"
            if not refused:
                forecast_response.raise_for_status()
            forecast = None if refused else forecast_response.json()

            anomaly_response = client.post("/v1/anomaly", json=request)
            anomaly_response.raise_for_status()
            anomaly = anomaly_response.json()

            with engine.begin() as connection:
                for item in forecast["forecasts"] if forecast else ():
                    connection.execute(
                        text(
                            """
                            INSERT INTO forecasts (
                                made_at, device_id, horizon_h, target_time,
                                pred_level_pct, model_name, model_version
                            )
                            VALUES (
                                :made_at, :device_id, :horizon_h, :target_time,
                                :pred_level_pct, :model_name, :model_version
                            )
                            ON CONFLICT (device_id, horizon_h, made_at)
                            DO UPDATE SET
                                target_time = EXCLUDED.target_time,
                                pred_level_pct = EXCLUDED.pred_level_pct,
                                model_name = EXCLUDED.model_name,
                                model_version = EXCLUDED.model_version
                            """
                        ),
                        {
                            "made_at": forecast["as_of"],
                            "device_id": device_id,
                            "horizon_h": item["horizon_h"],
                            "target_time": item["target_time"],
                            "pred_level_pct": item["pred_level_pct"],
                            "model_name": item["model"],
                            "model_version": item["version"],
                        },
                    )

                connection.execute(
                    text(
                        """
                        INSERT INTO anomaly_scores (
                            time, device_id, score, is_anomaly, diagnosis, features, model_version
                        )
                        VALUES (
                            :time, :device_id, :score, :is_anomaly, :diagnosis,
                            CAST(:features AS JSONB), :model_version
                        )
                        ON CONFLICT (device_id, time)
                        DO UPDATE SET
                            score = EXCLUDED.score,
                            is_anomaly = EXCLUDED.is_anomaly,
                            diagnosis = EXCLUDED.diagnosis,
                            features = EXCLUDED.features,
                            model_version = EXCLUDED.model_version
                        """
                    ),
                    {
                        "time": anomaly["as_of"],
                        "device_id": device_id,
                        "score": anomaly["anomaly_score"],
                        "is_anomaly": anomaly["is_anomaly"],
                        "diagnosis": anomaly["diagnosis"],
                        "features": json.dumps(
                            {
                                **anomaly["features"],
                                "threshold": anomaly["threshold"],
                                "forecast_refused": refused,
                            }
                        ),
                        "model_version": anomaly["version"],
                    },
                )

                if forecast:
                    autonomy = forecast["autonomy"]
                    autonomy_details = json.dumps(
                        {
                            "level_now_pct": forecast["level_now_pct"],
                            "critical_pct": autonomy["critical_pct"],
                        }
                    )
                    for metric, value in (
                        ("autonomy_rate_h", autonomy["rate_h"]),
                        ("autonomy_profile_h", autonomy["profile_h"]),
                        ("autonomy_forecast_eta_h", autonomy["forecast_eta_h"]),
                    ):
                        if value is None:
                            continue
                        connection.execute(
                            text(
                                """
                                INSERT INTO monitoring_metrics (
                                    time, device_id, metric, value, model_version, details
                                )
                                VALUES (
                                    :time, :device_id, :metric, :value, :model_version,
                                    CAST(:details AS JSONB)
                                )
                                ON CONFLICT (device_id, metric, time)
                                DO UPDATE SET
                                    value = EXCLUDED.value,
                                    model_version = EXCLUDED.model_version,
                                    details = EXCLUDED.details
                                """
                            ),
                            {
                                "time": forecast["as_of"],
                                "device_id": device_id,
                                "metric": metric,
                                "value": value,
                                "model_version": forecast["forecasts"][0]["version"],
                                "details": autonomy_details,
                            },
                        )

                # Commit inference rows and their alert decision together.
                if refused:
                    process_sensor_fault(connection, device_id, as_of.to_pydatetime(), anomaly)
                else:
                    process_forecast_alerts(
                        connection,
                        device_id=device_id,
                        as_of=as_of.to_pydatetime(),
                        forecast=forecast,
                    )
            processed += 1

    logger.info("Stored %d forecast/anomaly sets for %s", processed, device_id)
    dispatch_pending_alerts(engine)
    return processed


def watchdog_job() -> None:
    """Raise/recover an offline alert only for live Wokwi telemetry."""
    engine = _engine()
    device_id = os.environ.get("DEVICE_ID", "tank-01")
    with engine.connect() as connection:
        row = (
            connection.execute(
                text(
                    """
                SELECT max(time) AS last_data_time, max(ingested_at) AS last_ingested_at
                FROM measurements
                WHERE device_id = :device_id AND source = 'wokwi'
                """
                ),
                {"device_id": device_id},
            )
            .mappings()
            .one()
        )

    last_data_time = row["last_data_time"]
    last_ingested_at = row["last_ingested_at"]
    if last_ingested_at is None:
        dispatch_pending_alerts(engine)
        return

    is_offline = (datetime.now(timezone.utc) - last_ingested_at).total_seconds() > 5 * 60
    process_device_offline_alert(
        engine,
        device_id=device_id,
        last_data_time=last_data_time,
        offline=is_offline,
    )
    dispatch_pending_alerts(engine)
