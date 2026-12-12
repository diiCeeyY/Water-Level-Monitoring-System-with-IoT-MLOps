from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sqlalchemy import text
from sqlalchemy.engine import Engine

from wlm.alerts.engine import dispatch_pending_alerts
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.monitoring.drift import DRIFT_FEATURES, DriftResult, run_data_drift
from wlm.monitoring.performance import RollingMAE, update_rolling_mae
from wlm.monitoring.policy import (
    PerformanceCheck,
    RetrainPolicyConfig,
    evaluate_retrain_policy,
)

logger = logging.getLogger(__name__)

_DAILY_CHECK_METRIC = "mae_6h_daily_check"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_utc_datetime(value: datetime | pd.Timestamp) -> datetime:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Monitoring timestamp must be valid.")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def _load_params(path: str | Path) -> Mapping[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, Mapping):
        raise ValueError(f"Parameters file {path} must contain a YAML mapping.")
    return params


def _load_served_model(version: str) -> tuple[ForecastBundle, float, str]:
    import mlflow
    from mlflow import MlflowClient

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    client = MlflowClient(tracking_uri=tracking_uri)
    model = client.get_model_version("wlm-forecast-6h", version)
    run = client.get_run(model.run_id)
    reference_mae = run.data.metrics.get("val_mae")
    if reference_mae is None:
        raise ValueError(f"Serving run {model.run_id} has no val_mae metric.")
    bundle_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/wlm-forecast-6h/{version}"
    )
    bundle_dir = Path(bundle_path)
    bundle = ForecastBundle.load(bundle_dir)
    bundle.version = str(version)
    reference_manifest = (bundle.metadata or {}).get("reference_manifest")
    if reference_manifest is not None:
        if not isinstance(reference_manifest, Mapping):
            raise ValueError("Bundle reference_manifest must be a mapping.")
        reference_path = bundle_dir / "reference_features.parquet"
        expected_hash = reference_manifest.get("sha256")
        if (
            bundle.reference_features is None
            or not isinstance(expected_hash, str)
            or _sha256_file(reference_path) != expected_hash
        ):
            raise ValueError("Bundle reference features do not match their manifest hash.")
        expected_rows = reference_manifest.get("rows")
        if expected_rows != len(bundle.reference_features):
            raise ValueError("Bundle reference feature row count does not match its manifest.")
        expected_schema = reference_manifest.get("feature_schema")
        if expected_schema != list(bundle.reference_features.columns):
            raise ValueError("Bundle reference feature schema does not match its manifest.")
        expected_schema_hash = reference_manifest.get("feature_schema_sha256")
        actual_schema_hash = hashlib.sha256(
            json.dumps(list(bundle.reference_features.columns), separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        if expected_schema_hash != actual_schema_hash:
            raise ValueError("Bundle reference feature schema hash does not match its manifest.")
    return bundle, float(reference_mae), _sha256_file(bundle_dir / "model.joblib")


def _current_drift_features(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime,
    profile: pd.DataFrame,
    window_days: int,
) -> pd.DataFrame:
    current_start = pd.Timestamp(as_of) - pd.Timedelta(days=window_days)
    warmup_start = current_start - pd.Timedelta(days=7)
    with engine.connect() as connection:
        raw = pd.read_sql(
            text(
                """
                SELECT device_id, time AS ts, level_pct, volume_l, pump_on, sensor_ok
                FROM measurements
                WHERE device_id = :device_id
                  AND time >= :warmup_start AND time <= :as_of
                ORDER BY time
                """
            ),
            connection,
            params={
                "device_id": device_id,
                "warmup_start": warmup_start.to_pydatetime(),
                "as_of": as_of,
            },
        )
    if raw.empty:
        return pd.DataFrame(columns=DRIFT_FEATURES)
    grid = resample_to_grid(raw)
    features = build_forecasting_features(grid, profile=profile)
    current = features.loc[
        features["time"].gt(current_start)
        & features["time"].le(pd.Timestamp(as_of))
        & features["level"].notna(),
        list(DRIFT_FEATURES),
    ]
    return current.reset_index(drop=True)


def _analyze_drift(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime,
    bundle: ForecastBundle,
    model_sha256: str | None = None,
    window_days: int,
    min_rows: int,
) -> DriftResult | None:
    reference = bundle.reference_features
    if reference is None:
        logger.warning(
            "Serving model %s has no stored training reference features; "
            "skipping Evidently drift analysis.",
            bundle.model_name,
        )
        return None
    missing = set(DRIFT_FEATURES).difference(reference.columns)
    if missing:
        logger.warning(
            "Serving model %s has an incomplete drift reference; missing columns: %s.",
            bundle.model_name,
            sorted(missing),
        )
        return None
    current = _current_drift_features(
        engine,
        device_id=device_id,
        as_of=as_of,
        profile=bundle.profile,
        window_days=window_days,
    )
    if len(current) < min_rows:
        logger.info(
            "Only %d current feature rows are available; drift analysis needs %d.",
            len(current),
            min_rows,
        )
        return None
    report_dir = Path(os.environ.get("EVIDENTLY_REPORT_DIR", "/data/snapshots/evidently"))
    report_path = report_dir / f"drift_{pd.Timestamp(as_of):%Y%m%dT%H%M%SZ}.html"
    try:
        drift = run_data_drift(
            current.loc[:, list(DRIFT_FEATURES)],
            reference.loc[:, list(DRIFT_FEATURES)],
            report_path=report_path,
        )
        reference_manifest = (bundle.metadata or {}).get("reference_manifest")
        if reference_manifest is not None and not isinstance(reference_manifest, Mapping):
            raise ValueError("Bundle reference_manifest must be a mapping.")
        comparison_end = pd.Timestamp(_as_utc_datetime(as_of))
        report_data = {
            "model": {
                "name": bundle.model_name,
                "version": bundle.version,
                "sha256": model_sha256,
            },
            "reference": {
                "manifest": dict(reference_manifest) if reference_manifest is not None else None,
                "rows": len(reference),
                "features": list(DRIFT_FEATURES),
            },
            "comparison": {
                "start_exclusive": (comparison_end - pd.Timedelta(days=window_days)).isoformat(),
                "end_inclusive": comparison_end.isoformat(),
                "window_days": window_days,
                "rows": len(current),
            },
            "result": {
                "drift_share": drift.drift_share,
                "n_drifted": drift.n_drifted,
                "n_tested": drift.n_tested,
                "feature_results": [asdict(item) for item in drift.feature_results],
            },
            "html_report": report_path.name,
        }
        report_path.with_suffix(".json").write_text(
            json.dumps(report_data, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return drift
    except (OSError, ValueError) as exc:
        logger.warning("Evidently drift analysis failed for %s: %s", device_id, exc)
        return None


def _queue_alert(
    engine: Engine, *, device_id: str, message: str, payload: Mapping[str, Any]
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO alerts (time, device_id, alert_type, severity, message, payload)
                VALUES (:time, :device_id, 'DRIFT_PERFORMANCE_DEGRADED', 'warning',
                        :message, CAST(:payload AS JSONB))
                """
            ),
            {
                "time": datetime.now(timezone.utc),
                "device_id": device_id,
                "message": message,
                "payload": json.dumps(payload, allow_nan=False),
            },
        )


def _finalize_interrupted_events(
    engine: Engine,
    *,
    as_of: datetime,
    error: str,
) -> int:
    finished_at = datetime.now(timezone.utc)
    with engine.begin() as connection:
        rows = connection.execute(
            text(
                """
                UPDATE retrain_events
                SET finished_at = :finished_at,
                    reason = reason || CAST(:failure AS JSONB),
                    promoted = FALSE
                WHERE trigger = 'performance'
                  AND finished_at IS NULL
                  AND reason->>'as_of' = :as_of
                RETURNING id, reason->>'horizon' AS horizon
                """
            ),
            {
                "finished_at": finished_at,
                "failure": json.dumps({"status": "worker_subprocess_failed", "error": error}),
                "as_of": pd.Timestamp(as_of).isoformat(),
            },
        ).mappings()
        rows = list(rows)
        for row in rows:
            connection.execute(
                text(
                    """
                    INSERT INTO alerts (time, device_id, alert_type, severity, message, payload)
                    VALUES (:time, :device_id, 'RETRAIN_FAILED', 'warning', :message,
                            CAST(:payload AS JSONB))
                    """
                ),
                {
                    "time": finished_at,
                    "device_id": os.environ.get("DEVICE_ID", "tank-01"),
                    "message": f"{row['horizon']} retraining subprocess failed.",
                    "payload": json.dumps(
                        {
                            "event_id": row["id"],
                            "horizon": row["horizon"],
                            "status": "worker_subprocess_failed",
                            "error": error,
                        }
                    ),
                },
            )
    return len(rows)


def _run_retraining(
    engine: Engine,
    *,
    as_of: datetime,
    device_id: str,
    params_path: str,
    reason: Mapping[str, Any],
    timeout_seconds: int,
) -> None:
    if timeout_seconds <= 0:
        raise ValueError("RETRAIN_TIMEOUT_SECONDS must be greater than zero.")
    as_of = _as_utc_datetime(as_of)
    command = [
        sys.executable,
        "-m",
        "wlm.training.retrain",
        "--as-of",
        pd.Timestamp(as_of).isoformat(),
        "--device-id",
        device_id,
        "--params",
        params_path,
        "--snapshot-dir",
        os.environ.get("RETRAIN_SNAPSHOT_DIR", "/data/snapshots"),
        "--trigger",
        "performance",
        "--reason-json",
        json.dumps(reason, allow_nan=False),
        "--mlflow-uri",
        os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
    ]
    try:
        result = subprocess.run(command, timeout=timeout_seconds, check=False)
    except subprocess.TimeoutExpired as exc:
        error = f"retraining exceeded {timeout_seconds} seconds"
        _finalize_interrupted_events(engine, as_of=as_of, error=error)
        dispatch_pending_alerts(engine)
        raise TimeoutError(error) from exc
    if result.returncode:
        error = f"retraining exited with status {result.returncode}"
        _finalize_interrupted_events(engine, as_of=as_of, error=error)
        dispatch_pending_alerts(engine)
        raise subprocess.CalledProcessError(result.returncode, command)


def _daily_check_due(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime,
    result: RollingMAE,
    check_interval: timedelta,
) -> bool:
    if result.mae is None:
        return False
    with engine.connect() as connection:
        last_check = connection.execute(
            text(
                """
                SELECT max(time) FROM monitoring_metrics
                WHERE device_id = :device_id AND metric = :metric
                  AND model_version = :model_version
                """
            ),
            {
                "device_id": device_id,
                "metric": _DAILY_CHECK_METRIC,
                "model_version": result.model_version,
            },
        ).scalar_one_or_none()
    return last_check is None or as_of - last_check >= check_interval


def _persist_daily_metrics(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime,
    current: RollingMAE,
    drift: DriftResult | None,
    window_days: int,
) -> None:
    metrics = [
        (_DAILY_CHECK_METRIC, current.mae, {"sample_count": current.sample_count}),
    ]
    if drift is not None:
        details = {
            "n_drifted": drift.n_drifted,
            "n_tested": drift.n_tested,
            "window_days": window_days,
        }
        metrics.extend(
            [
                ("drift_share", drift.drift_share, details),
                ("drift_n_drifted", float(drift.n_drifted), details),
                ("drift_n_tested", float(drift.n_tested), details),
            ]
        )
    with engine.begin() as connection:
        for metric, value, details in metrics:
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
                    DO UPDATE SET value = EXCLUDED.value,
                                  model_version = EXCLUDED.model_version,
                                  details = EXCLUDED.details
                    """
                ),
                {
                    "time": as_of,
                    "device_id": device_id,
                    "metric": metric,
                    "value": value,
                    "model_version": current.model_version,
                    "details": json.dumps(details),
                },
            )


def _queue_drift_alert(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime,
    drift: DriftResult,
    threshold: float,
    model_version: str,
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO alerts (time, device_id, alert_type, severity, message, payload)
                VALUES (:time, :device_id, 'DRIFT_DETECTED', 'info', :message,
                        CAST(:payload AS JSONB))
                """
            ),
            {
                "time": datetime.now(timezone.utc),
                "device_id": device_id,
                "message": f"Input drift share is {drift.drift_share:.0%}.",
                "payload": json.dumps(
                    {
                        "as_of": as_of.isoformat(),
                        "model_version": model_version,
                        "drift_share": drift.drift_share,
                        "n_drifted": drift.n_drifted,
                        "n_tested": drift.n_tested,
                        "threshold": threshold,
                    }
                ),
            },
        )


def _evaluate_daily_policy(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime,
    params: Mapping[str, Any],
    current: RollingMAE,
    params_path: str,
) -> None:
    config = RetrainPolicyConfig.from_params(params)
    if not _daily_check_due(
        engine,
        device_id=device_id,
        as_of=as_of,
        result=current,
        check_interval=config.check_interval,
    ):
        return

    bundle, reference_mae, model_sha256 = _load_served_model(current.model_version)
    if not math.isfinite(reference_mae) or reference_mae <= 0:
        raise ValueError(f"Serving model v{current.model_version} has invalid val_mae.")
    monitoring = params.get("monitoring", {})
    if not isinstance(monitoring, Mapping):
        raise ValueError("monitoring parameters must be a mapping.")
    drift_window_days = int(monitoring.get("drift_window_days", 7))
    drift_min_rows = int(monitoring.get("drift_min_rows", 96))
    if drift_window_days <= 0 or drift_min_rows <= 0:
        raise ValueError("Drift window and minimum row settings must be positive.")
    drift = _analyze_drift(
        engine,
        device_id=device_id,
        as_of=as_of,
        bundle=bundle,
        model_sha256=model_sha256,
        window_days=drift_window_days,
        min_rows=drift_min_rows,
    )

    with engine.connect() as connection:
        rows = (
            connection.execute(
                text(
                    """
                    SELECT time, value FROM monitoring_metrics
                    WHERE device_id = :device_id AND metric = :metric
                      AND model_version = :model_version
                    ORDER BY time DESC LIMIT :limit
                    """
                ),
                {
                    "device_id": device_id,
                    "metric": _DAILY_CHECK_METRIC,
                    "model_version": current.model_version,
                    "limit": config.consecutive_checks,
                },
            )
            .mappings()
            .all()
        )
        last_promotion = connection.execute(
            text(
                """
                SELECT max((reason->>'as_of')::timestamptz)
                FROM retrain_events
                WHERE promoted IS TRUE AND reason->>'as_of' IS NOT NULL
                """
            )
        ).scalar_one_or_none()
        attempt_cutoff = as_of - config.check_interval * config.max_attempts
        if last_promotion is not None:
            attempt_cutoff = max(attempt_cutoff, last_promotion)
        attempts = connection.execute(
            text(
                """
                SELECT count(DISTINCT reason->>'as_of') FROM retrain_events
                WHERE trigger = 'performance'
                  AND reason->>'as_of' IS NOT NULL
                  AND (reason->>'as_of')::timestamptz >= :cutoff
                """
            ),
            {"cutoff": attempt_cutoff},
        ).scalar_one()

    checks = [
        *[
            PerformanceCheck(checked_at=row["time"], mae_6h_rolling=float(row["value"]))
            for row in reversed(rows)
        ],
        PerformanceCheck(checked_at=as_of, mae_6h_rolling=current.mae),
    ]
    decision = evaluate_retrain_policy(
        checks,
        reference_mae=reference_mae,
        drift_share=drift.drift_share if drift is not None else None,
        attempts_in_degraded_period=int(attempts),
        last_promotion_at=last_promotion,
        config=config,
    )
    _persist_daily_metrics(
        engine,
        device_id=device_id,
        as_of=as_of,
        current=current,
        drift=drift,
        window_days=drift_window_days,
    )
    if drift is not None and drift.drift_share >= config.drift_share_warn:
        _queue_drift_alert(
            engine,
            device_id=device_id,
            as_of=as_of,
            drift=drift,
            threshold=config.drift_share_warn,
            model_version=current.model_version,
        )
    logger.info(
        "Monitoring policy at %s: %s (6h MAE=%s, reference=%.3f, drift_share=%s)",
        as_of.isoformat(),
        decision.reason,
        current.mae,
        reference_mae,
        drift.drift_share if drift is not None else None,
    )

    reason = {
        "as_of": as_of.isoformat(),
        "rolling_mae_6h": current.mae,
        "reference_mae": reference_mae,
        "threshold_mae": decision.threshold_mae,
        "consecutive_degraded_checks": decision.consecutive_degraded_checks,
        "drift_share": drift.drift_share if drift is not None else None,
    }
    if decision.should_retrain:
        _queue_alert(
            engine,
            device_id=device_id,
            message=(
                f"6h rolling MAE {current.mae:.2f} pp exceeds the retraining threshold "
                f"of {decision.threshold_mae:.2f} pp."
            ),
            payload=reason,
        )
    if (
        drift is not None and drift.drift_share >= config.drift_share_warn
    ) or decision.should_retrain:
        dispatch_pending_alerts(engine)
    if not decision.should_retrain:
        return

    retrain = params.get("retrain", {})
    if not isinstance(retrain, Mapping):
        raise ValueError("retrain parameters must be a mapping.")
    timeout_seconds = int(
        os.environ.get(
            "RETRAIN_TIMEOUT_SECONDS",
            str(retrain.get("timeout_seconds", 1800)),
        )
    )
    _run_retraining(
        engine,
        as_of=as_of,
        device_id=device_id,
        params_path=params_path,
        reason=reason,
        timeout_seconds=timeout_seconds,
    )


def monitor_job(engine: Engine | None = None) -> None:
    """Update rolling forecast error and trigger gated retraining on degraded data-time checks."""
    if engine is None:
        from wlm.worker.jobs import _engine

        engine = _engine()
    device_id = os.environ.get("DEVICE_ID", "tank-01")
    params_path = os.environ.get("PARAMS_PATH", "/app/params.yaml")
    params = _load_params(params_path)
    monitoring = params.get("monitoring", {})
    if not isinstance(monitoring, Mapping):
        raise ValueError("monitoring parameters must be a mapping.")

    with engine.connect() as connection:
        as_of = connection.execute(
            text("SELECT max(time) FROM measurements WHERE device_id = :device_id"),
            {"device_id": device_id},
        ).scalar_one_or_none()
    if as_of is None:
        logger.info("No measurements for %s; skipping monitoring", device_id)
        return
    as_of = _as_utc_datetime(as_of)

    results = update_rolling_mae(
        engine,
        device_id=device_id,
        as_of=as_of,
        window_h=int(monitoring.get("mae_window_h", 48)),
        min_points=int(monitoring.get("mae_min_points", 96)),
    )
    logger.info("Updated rolling MAE for %s at %s: %s", device_id, as_of, results)
    current = next((item for item in results if item.horizon_h == 6), None)
    if current is None or current.mae is None:
        return
    _evaluate_daily_policy(
        engine,
        device_id=device_id,
        as_of=as_of,
        params=params,
        current=current,
        params_path=params_path,
    )
