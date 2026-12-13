"""Train, gate, and optionally promote forecast challengers from a DB snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from wlm.features.forecasting import GRID_STEP, build_forecasting_features, fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.baselines import PersistenceBaseline
from wlm.models.bundle import ForecastBundle, compute_feature_set_hash
from wlm.training.evaluate import compute_metrics
from wlm.training.gate import GateDecision, evaluate_forecast_gate, promote_in_mlflow
from wlm.training.sealed import ensure_not_sealed_training_data
from wlm.training.split import WARMUP_DAYS, SplitBoundaries, apply_split
from wlm.training.train_forecast import HORIZONS, log_to_mlflow, train_one_horizon

logger = logging.getLogger(__name__)

_SNAPSHOT_COLUMNS = (
    "device_id",
    "ts",
    "level_pct",
    "volume_l",
    "pump_on",
    "sensor_ok",
)
_RETRAIN_HORIZONS = tuple(HORIZONS)


@dataclass(frozen=True)
class SnapshotExport:
    path: Path
    sha256: str
    row_count: int
    masked_fault_rows: int


class _PromotionRollbackError(RuntimeError):
    pass


def _as_utc(value: datetime | pd.Timestamp | str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("as_of must be a valid timestamp.")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.floor("15min")


def build_retraining_boundaries(
    as_of: datetime | pd.Timestamp | str,
    *,
    train_window_days: int,
    validation_days: int,
    holdout_days: int,
    warmup_days: int = WARMUP_DAYS,
    max_horizon_steps: int = max(HORIZONS.values()),
) -> SplitBoundaries:
    """Create recent chronological boundaries with a matured holdout and warmup."""
    if train_window_days <= validation_days or validation_days <= 0:
        raise ValueError("train_window_days must be greater than positive validation_days.")
    if holdout_days <= 0:
        raise ValueError("holdout_days must be greater than zero.")
    if warmup_days < 0:
        raise ValueError("warmup_days must be non-negative.")
    if max_horizon_steps <= 0:
        raise ValueError("max_horizon_steps must be greater than zero.")

    end = _as_utc(as_of) + GRID_STEP
    horizon = max_horizon_steps * GRID_STEP
    test_start = end - pd.Timedelta(days=holdout_days) - horizon
    val_start = test_start - pd.Timedelta(days=validation_days)
    train_start = val_start - pd.Timedelta(days=train_window_days - validation_days)
    start = train_start - pd.Timedelta(days=warmup_days)
    return SplitBoundaries(
        start=start,
        train_start=train_start,
        val_start=val_start,
        test_start=test_start,
        end=end,
    )


def mask_diagnosed_sensor_faults(measurements: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Null diagnosed sensor-fault values without removing timestamps or cadence."""
    required = {*_SNAPSHOT_COLUMNS, "diagnosed_sensor_fault"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"snapshot rows are missing columns: {', '.join(sorted(missing))}.")

    frame = measurements.copy()
    diagnosed = frame["diagnosed_sensor_fault"].fillna(False).astype(bool)
    valid_sensor = frame["sensor_ok"].fillna(False).astype(bool) & ~diagnosed
    masked_count = int(diagnosed.sum())
    frame.loc[~valid_sensor, ["level_pct", "volume_l"]] = np.nan
    frame["sensor_ok"] = valid_sensor
    return frame.loc[:, _SNAPSHOT_COLUMNS].copy(), masked_count


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_snapshot(
    engine: Engine,
    *,
    device_id: str,
    boundaries: SplitBoundaries,
    as_of: datetime | pd.Timestamp | str,
    output_dir: str | Path,
) -> SnapshotExport:
    """Export a cadence-preserving Parquet snapshot with diagnosed faults masked."""
    as_of_utc = _as_utc(as_of)
    query = text(
        """
        SELECT
            m.device_id,
            m.time AS ts,
            m.level_pct,
            m.volume_l,
            m.pump_on,
            m.sensor_ok,
            EXISTS (
                SELECT 1
                FROM anomaly_scores AS a
                WHERE a.device_id = m.device_id
                  AND a.diagnosis IN (
                      'sensor_invalid', 'sensor_frozen', 'sensor_blocked', 'sensor_spike'
                  )
                  AND a.time >= m.time
                  AND a.time < m.time + INTERVAL '15 minutes'
            ) AS diagnosed_sensor_fault
        FROM measurements AS m
        WHERE m.device_id = :device_id
          AND m.time >= :start_time
          AND m.time <= :as_of
        ORDER BY m.time
        """
    )
    with engine.connect() as connection:
        rows = pd.read_sql(
            query,
            connection,
            params={
                "device_id": device_id,
                "start_time": boundaries.start.to_pydatetime(),
                "as_of": as_of_utc.to_pydatetime(),
            },
        )
    if rows.empty:
        raise ValueError(f"No measurements found for device {device_id!r} in the snapshot window.")

    snapshot, masked_count = mask_diagnosed_sensor_faults(rows)
    snapshot["ts"] = pd.to_datetime(snapshot["ts"], utc=True, errors="raise")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    name_prefix = f"live_{as_of_utc.strftime('%Y%m%dT%H%M%SZ')}"
    temporary_path = directory / f".{name_prefix}.tmp.parquet"
    try:
        snapshot.to_parquet(temporary_path, index=False)
        digest = _sha256_file(temporary_path)
        path = directory / f"{name_prefix}_{digest[:8]}.parquet"
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return SnapshotExport(
        path=path,
        sha256=digest,
        row_count=len(snapshot),
        masked_fault_rows=masked_count,
    )


def _load_params(params_path: str | Path) -> dict[str, Any]:
    params = yaml.safe_load(Path(params_path).read_text(encoding="utf-8"))
    if not isinstance(params, Mapping):
        raise ValueError("params.yaml must contain a mapping.")
    return dict(params)


def _training_settings(params: Mapping[str, Any]) -> tuple[int, int, int, int]:
    retrain = params.get("retrain")
    split = params.get("split")
    if not isinstance(retrain, Mapping) or not isinstance(split, Mapping):
        raise ValueError("params.yaml must define retrain and split mappings.")
    split_days = split.get("days")
    if not isinstance(split_days, list) or len(split_days) < 2:
        raise ValueError("split.days must contain training and validation day counts.")
    train_window_days = int(retrain.get("train_window_days", 60))
    validation_days = int(split_days[1])
    holdout_days = int(retrain.get("holdout_days", 2))
    trials = int(retrain.get("lgbm_trials", 2))
    if trials < 1:
        raise ValueError("retrain.lgbm_trials must be at least one.")
    return train_window_days, validation_days, holdout_days, trials


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    return value


def _start_event(
    engine: Engine,
    *,
    trigger: str,
    horizon: str,
    reason: Mapping[str, Any],
    started_at: datetime,
) -> int:
    detail = dict(reason, horizon=horizon, status="started")
    with engine.begin() as connection:
        result = connection.execute(
            text(
                """
                INSERT INTO retrain_events (started_at, trigger, reason)
                VALUES (:started_at, :trigger, CAST(:reason AS JSONB))
                RETURNING id
                """
            ),
            {
                "started_at": started_at,
                "trigger": trigger,
                "reason": json.dumps(_json_safe(detail), default=str, allow_nan=False),
            },
        )
        return int(result.scalar_one())


def _finish_event(
    engine: Engine,
    *,
    event_id: int,
    reason: Mapping[str, Any],
    champion_version_before: str | None = None,
    challenger_version: str | None,
    champion_mae: float | None,
    challenger_mae: float | None,
    promoted: bool | None,
    mlflow_run_id: str | None,
    alert: Mapping[str, Any] | None = None,
) -> None:
    finished_at = datetime.now(timezone.utc)
    with engine.begin() as connection:
        result = connection.execute(
            text(
                """
                UPDATE retrain_events
                SET finished_at = :finished_at,
                    reason = CAST(:reason AS JSONB),
                    champion_before = :champion_version_before,
                    challenger_version = :challenger_version,
                    mae_champion = :mae_champion,
                    mae_challenger = :mae_challenger,
                    promoted = :promoted,
                    mlflow_run_id = :mlflow_run_id
                WHERE id = :event_id AND finished_at IS NULL
                """
            ),
            {
                "finished_at": finished_at,
                "reason": json.dumps(_json_safe(dict(reason)), default=str, allow_nan=False),
                "champion_version_before": champion_version_before,
                "challenger_version": challenger_version,
                "mae_champion": champion_mae,
                "mae_challenger": challenger_mae,
                "promoted": promoted,
                "mlflow_run_id": mlflow_run_id,
                "event_id": event_id,
            },
        )
        if result.rowcount != 1:
            raise RuntimeError(f"Retraining event {event_id} was not finalized exactly once.")
        if alert is not None:
            connection.execute(
                text(
                    """
                    INSERT INTO alerts (time, device_id, alert_type, severity, message, payload)
                    VALUES (
                        :time, :device_id, :alert_type, :severity, :message,
                        CAST(:payload AS JSONB)
                    )
                    """
                ),
                {
                    "time": finished_at,
                    "device_id": alert["device_id"],
                    "alert_type": alert["alert_type"],
                    "severity": alert["severity"],
                    "message": alert["message"],
                    "payload": json.dumps(
                        _json_safe(dict(alert["payload"])), default=str, allow_nan=False
                    ),
                },
            )


def _finite_metric(metrics: Mapping[str, Any] | None, key: str) -> float | None:
    if metrics is None:
        return None
    try:
        value = float(metrics[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _ensure_registered_model(client: Any, model_name: str) -> None:
    from mlflow.exceptions import MlflowException

    try:
        client.create_registered_model(model_name)
    except MlflowException:
        client.get_registered_model(model_name)


def _load_champion(
    mlflow: Any,
    model_name: str,
    version: str | None,
    cache_dir: Path,
) -> ForecastBundle | None:
    if version is None:
        return None
    artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{model_name}/{version}",
        dst_path=str(cache_dir / model_name),
    )
    return ForecastBundle.load(artifact_path)


def _score_model(
    model: ForecastBundle,
    test: pd.DataFrame,
    *,
    horizon_col: str,
) -> dict[str, float]:
    predictions = model.predict(test)
    if len(predictions) != len(test) or not np.isfinite(predictions).all():
        raise ValueError("Model produced missing or non-finite holdout predictions.")
    metrics = compute_metrics(
        test[horizon_col].to_numpy(dtype=float),
        predictions,
        test["level"].to_numpy(dtype=float),
    )
    return {
        "mae": float(metrics["mae"]),
        "bias": float(metrics["bias"]),
        "mae_low": float(metrics["mae_low"]),
    }


def _reload_api(
    api_base_url: str,
    admin_token: str,
    *,
    expected_models: Sequence[str] = (),
) -> None:
    request = Request(
        f"{api_base_url.rstrip('/')}/admin/reload",
        data=b"",
        headers={"X-Admin-Token": admin_token},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"API model reload returned HTTP {exc.code}.") from exc
    except URLError as exc:
        raise RuntimeError("API model reload could not reach the serving API.") from exc
    if not isinstance(payload, dict) or payload.get("status") != "reloaded":
        raise RuntimeError("API model reload returned an invalid response.")
    reloaded = payload.get("reloaded")
    if not isinstance(reloaded, list) or not all(isinstance(item, str) for item in reloaded):
        raise RuntimeError("API model reload returned an invalid model list.")
    missing = set(expected_models).difference(reloaded)
    if missing:
        raise RuntimeError(f"API reload did not confirm expected models: {sorted(missing)}.")


def _restore_aliases(client: Any, model_name: str, aliases_before: Mapping[str, str]) -> None:
    current_aliases = client.get_registered_model(model_name).aliases
    for alias in ("champion", "previous"):
        expected = aliases_before.get(alias)
        current = current_aliases.get(alias)
        if expected is None and current is not None:
            client.delete_registered_model_alias(model_name, alias)
        elif expected is not None and current != expected:
            client.set_registered_model_alias(model_name, alias, expected)


def _promote_pair(
    client: Any,
    pending_results: list[dict[str, Any]],
    *,
    tracking_uri: str,
    api_base_url: str,
    api_admin_token: str,
) -> None:
    try:
        for item in pending_results:
            if not promote_in_mlflow(
                item["model_name"],
                item["challenger_version"],
                item["decision"],
                tracking_uri=tracking_uri,
            ):
                raise RuntimeError(
                    f"MLflow did not promote the passing {item['horizon']} challenger."
                )
        _reload_api(
            api_base_url,
            api_admin_token,
            expected_models=[
                f"{item['model_name']}:v{item['challenger_version']}" for item in pending_results
            ],
        )
    except Exception as promotion_error:
        try:
            for item in pending_results:
                _restore_aliases(client, item["model_name"], item["aliases_before"])
            expected_old_models = [
                f"{item['model_name']}:v{item['champion_version']}"
                for item in pending_results
                if item["champion_version"]
            ]
            _reload_api(
                api_base_url,
                api_admin_token,
                expected_models=expected_old_models,
            )
            for item in pending_results:
                client.set_model_version_tag(
                    item["model_name"],
                    item["challenger_version"],
                    "gate_status",
                    "RELOAD_FAILED_ROLLED_BACK",
                )
        except Exception as rollback_error:
            raise _PromotionRollbackError(
                "Paired promotion/reload failed and rollback could not be confirmed; "
                f"promotion error: {promotion_error}; rollback error: {rollback_error}"
            ) from promotion_error
        raise RuntimeError(
            "Paired promotion/reload failed; aliases were restored and API reload "
            f"was retried: {promotion_error}"
        ) from promotion_error


def _alert(
    *,
    device_id: str,
    alert_type: str,
    severity: str,
    message: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "device_id": device_id,
        "alert_type": alert_type,
        "severity": severity,
        "message": message,
        "payload": dict(payload),
    }


def run_retraining(
    engine: Engine,
    *,
    device_id: str,
    as_of: datetime | pd.Timestamp | str,
    params_path: str | Path = "params.yaml",
    snapshot_dir: str | Path = "/data/snapshots",
    trigger: str = "performance",
    trigger_reason: Mapping[str, Any] | None = None,
    mlflow_uri: str | None = None,
    api_base_url: str | None = None,
    api_admin_token: str | None = None,
    apply_promotion: bool = False,
) -> list[dict[str, Any]]:
    """Train and evaluate both horizons; promotion and API reload require opt-in."""
    if trigger not in {"performance", "manual"}:
        raise ValueError("trigger must be 'performance' or 'manual'.")
    if not device_id.strip():
        raise ValueError("device_id must not be empty.")
    if apply_promotion:
        parsed_api_url = urlsplit(api_base_url or "")
        if parsed_api_url.scheme not in {"http", "https"} or not parsed_api_url.netloc:
            raise ValueError("A valid API_BASE_URL is required for promotion.")
        if (
            not api_admin_token
            or not api_admin_token.strip()
            or api_admin_token.strip().casefold() == "changeme"
        ):
            raise ValueError("A non-placeholder API_ADMIN_TOKEN is required for promotion.")

    as_of_utc = _as_utc(as_of)
    params_file = Path(params_path)
    params = _load_params(params_file)
    train_days, validation_days, holdout_days, trials = _training_settings(params)
    snapshot_boundaries = build_retraining_boundaries(
        as_of_utc,
        train_window_days=train_days,
        validation_days=validation_days,
        holdout_days=holdout_days,
    )
    boundaries_by_horizon = {
        horizon: build_retraining_boundaries(
            as_of_utc,
            train_window_days=train_days,
            validation_days=validation_days,
            holdout_days=holdout_days,
            max_horizon_steps=HORIZONS[horizon],
        )
        for horizon in _RETRAIN_HORIZONS
    }
    reason_base = {
        **dict(trigger_reason or {}),
        "as_of": as_of_utc.isoformat(),
        "snapshot_start": snapshot_boundaries.start.isoformat(),
        "train_window_days": train_days,
        "validation_days": validation_days,
        "holdout_days": holdout_days,
        "warmup_days": WARMUP_DAYS,
    }
    event_reasons = {
        horizon: {
            **reason_base,
            "split_boundaries": {
                name: getattr(boundaries, name).isoformat()
                for name in ("start", "train_start", "val_start", "test_start", "end")
            },
        }
        for horizon, boundaries in boundaries_by_horizon.items()
    }
    started_at = datetime.now(timezone.utc)
    event_ids = {
        horizon: _start_event(
            engine,
            trigger=trigger,
            horizon=horizon,
            reason=event_reasons[horizon],
            started_at=started_at,
        )
        for horizon in _RETRAIN_HORIZONS
    }
    completed: set[str] = set()
    run_ids: dict[str, str | None] = {horizon: None for horizon in _RETRAIN_HORIZONS}
    candidate_versions: dict[str, str | None] = {horizon: None for horizon in _RETRAIN_HORIZONS}
    champion_maes: dict[str, float | None] = {horizon: None for horizon in _RETRAIN_HORIZONS}
    challenger_maes: dict[str, float | None] = {horizon: None for horizon in _RETRAIN_HORIZONS}

    try:
        snapshot = export_snapshot(
            engine,
            device_id=device_id,
            boundaries=snapshot_boundaries,
            as_of=as_of_utc,
            output_dir=snapshot_dir,
        )
        ensure_not_sealed_training_data(snapshot.path)
        raw = pd.read_parquet(snapshot.path)
        grid = resample_to_grid(raw)
        if grid.empty:
            raise ValueError("Snapshot produced an empty 15-minute grid.")
        profile = fit_consumption_profile(
            grid,
            train_start=snapshot_boundaries.train_start,
            train_end=snapshot_boundaries.val_start - GRID_STEP,
        )
        candidate_features = build_forecasting_features(grid, profile=profile)
        candidate_features = candidate_features.loc[
            candidate_features["level"].notna()
        ].reset_index(drop=True)
        if candidate_features.empty:
            raise ValueError("Snapshot produced no valid feature rows.")

        tracking_uri = mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("wlm-forecast")
        client = MlflowClient(tracking_uri=tracking_uri)
        aliases_by_horizon: dict[str, dict[str, str]] = {}
        champion_bundles: dict[str, ForecastBundle | None] = {}
        for horizon in _RETRAIN_HORIZONS:
            model_name = f"wlm-forecast-{horizon}"
            _ensure_registered_model(client, model_name)
            aliases = dict(client.get_registered_model(model_name).aliases)
            aliases_by_horizon[horizon] = aliases
            champion_bundles[horizon] = _load_champion(
                mlflow,
                model_name,
                aliases.get("champion"),
                Path(tempfile.gettempdir()),
            )

        serving_profile = (
            champion_bundles["6h"].profile if champion_bundles["6h"] is not None else profile
        )
        serving_features = build_forecasting_features(grid, profile=serving_profile)
        serving_features = serving_features.loc[serving_features["level"].notna()].reset_index(
            drop=True
        )
        pending_results: list[dict[str, Any]] = []

        for horizon in _RETRAIN_HORIZONS:
            event_id = event_ids[horizon]
            boundaries = boundaries_by_horizon[horizon]
            model_name = f"wlm-forecast-{horizon}"
            horizon_col = f"target_level_{horizon}"
            aliases_before = aliases_by_horizon[horizon]
            champion_version = aliases_before.get("champion")
            champion_bundle = champion_bundles[horizon]
            train_df, val_df, test_df = apply_split(
                candidate_features,
                boundaries,
                horizon_col=horizon_col,
                horizon_steps=HORIZONS[horizon],
            )
            _, _, serving_test_df = apply_split(
                serving_features,
                boundaries,
                horizon_col=horizon_col,
                horizon_steps=HORIZONS[horizon],
            )
            if train_df.empty or val_df.empty or test_df.empty:
                raise ValueError(f"Insufficient non-fault data for {horizon} retraining splits.")
            if (
                not test_df["time"]
                .reset_index(drop=True)
                .equals(serving_test_df["time"].reset_index(drop=True))
            ):
                raise ValueError(f"Candidate and serving holdout rows differ for {horizon}.")

            with mlflow.start_run(run_name=f"retrain-{horizon}-{trigger}") as active_run:
                run_ids[horizon] = active_run.info.run_id
                trained = train_one_horizon(
                    candidate_features,
                    horizon,
                    params=params,
                    profile=profile,
                    mlflow_run=active_run,
                    n_lgbm_trials=trials,
                    boundaries=boundaries,
                    purge_split_boundaries=True,
                )
                run_id = log_to_mlflow(
                    trained,
                    params_path=params_file,
                    data_path=snapshot.path,
                    trigger=trigger,
                )
                if run_id is None:
                    raise RuntimeError(f"MLflow failed to log the {horizon} retraining run.")
                run_ids[horizon] = run_id
                client.set_tag(run_id, "snapshot_sha256", snapshot.sha256)
                client.set_tag(run_id, "snapshot_rows", str(snapshot.row_count))
                client.set_tag(run_id, "masked_sensor_fault_rows", str(snapshot.masked_fault_rows))
                client.set_tag(run_id, "retraining_as_of", as_of_utc.isoformat())
                client.set_tag(run_id, "split_boundaries_purged", "true")
                client.log_artifact(run_id, str(snapshot.path), artifact_path="snapshot")

                candidate_bundle = ForecastBundle(
                    model=trained["best_model"],
                    horizon=horizon,
                    feature_cols=trained["feature_cols"],
                    profile=profile,
                    model_name=model_name,
                    version="pending",
                    reference_features=trained["reference_features"],
                    metadata={
                        "feature_set_hash": compute_feature_set_hash(trained["feature_cols"]),
                        "training_window": trained.get("training_window"),
                        "bias_blend_weight": trained["bias_blend_weight"],
                        "bias_blend_feature": "level",
                        "snapshot_sha256": snapshot.sha256,
                    },
                )
                with tempfile.TemporaryDirectory(prefix=f"wlm-retrain-{horizon}-") as directory:
                    bundle_path = candidate_bundle.save(Path(directory) / "model_bundle")
                    client.log_artifacts(run_id, str(bundle_path), artifact_path="model_bundle")
                    challenger_bundle = ForecastBundle.load(bundle_path)
                    candidate_metrics = _score_model(
                        challenger_bundle,
                        test_df,
                        horizon_col=horizon_col,
                    )
                    smoke_sample = test_df.head(10)
                    smoke_predictions = challenger_bundle.predict(smoke_sample)
                    smoke_passed = len(smoke_predictions) == len(smoke_sample) and bool(
                        np.isfinite(smoke_predictions).all()
                    )

            version = client.create_model_version(
                name=model_name,
                source=f"runs:/{run_id}/model_bundle",
                run_id=run_id,
            )
            challenger_version = str(version.version)
            candidate_versions[horizon] = challenger_version
            client.set_registered_model_alias(model_name, "challenger", challenger_version)
            client.set_model_version_tag(
                model_name, challenger_version, "snapshot_sha256", snapshot.sha256
            )

            persistence_metrics = compute_metrics(
                test_df[horizon_col].to_numpy(dtype=float),
                PersistenceBaseline().predict(test_df),
                test_df["level"].to_numpy(dtype=float),
            )
            persistence_mae = float(persistence_metrics["mae"])
            champion_metrics: dict[str, float] | None = None
            if champion_bundle is not None:
                try:
                    champion_metrics = _score_model(
                        champion_bundle,
                        serving_test_df,
                        horizon_col=horizon_col,
                    )
                except (ValueError, KeyError) as exc:
                    logger.warning(
                        "Existing champion %s v%s could not be scored on "
                        "the new feature schema: %s",
                        model_name,
                        champion_version,
                        exc,
                    )
                    champion_metrics = {"mae": math.inf}
            champion_maes[horizon] = _finite_metric(champion_metrics, "mae")
            challenger_maes[horizon] = _finite_metric(candidate_metrics, "mae")

            decision: GateDecision = evaluate_forecast_gate(
                candidate_metrics,
                {
                    "mae": persistence_mae,
                    "mae_low": float(persistence_metrics["mae_low"]),
                },
                champion_metrics=champion_metrics,
                feature_hash_match=(
                    challenger_bundle.feature_cols == trained["feature_cols"]
                    and challenger_bundle.feature_set_hash
                    == compute_feature_set_hash(trained["feature_cols"])
                ),
                smoke_test_passed=smoke_passed,
            )
            outcome_reason = {
                **event_reasons[horizon],
                "horizon": horizon,
                "snapshot_path": str(snapshot.path),
                "snapshot_sha256": snapshot.sha256,
                "snapshot_rows": snapshot.row_count,
                "masked_sensor_fault_rows": snapshot.masked_fault_rows,
                "gate_passed": decision.promoted,
                "gate_reasons": decision.reasons,
                "gate_metrics": _json_safe(decision.metrics_summary),
                "promotion_requested": apply_promotion,
            }
            outcome_alert = None
            if not decision.promoted:
                promote_in_mlflow(
                    model_name,
                    challenger_version,
                    decision,
                    tracking_uri=tracking_uri,
                )
                outcome_alert = _alert(
                    device_id=device_id,
                    alert_type="RETRAIN_REJECTED",
                    severity="warning",
                    message=(
                        f"{horizon} challenger v{challenger_version} failed the promotion gate; "
                        f"MAE {candidate_metrics['mae']:.2f} pp."
                    ),
                    payload={
                        "event_id": event_id,
                        "horizon": horizon,
                        "challenger_version": challenger_version,
                        "snapshot_sha256": snapshot.sha256,
                        "gate_reasons": decision.reasons,
                    },
                )
            elif not apply_promotion:
                client.set_model_version_tag(
                    model_name,
                    challenger_version,
                    "validated",
                    "true",
                )
                client.set_model_version_tag(
                    model_name,
                    challenger_version,
                    "gate_status",
                    "GATE_PASSED_AWAITING_APPROVAL",
                )

            pending_results.append(
                {
                    "horizon": horizon,
                    "event_id": event_id,
                    "model_name": model_name,
                    "aliases_before": aliases_before,
                    "champion_version": champion_version,
                    "challenger_version": challenger_version,
                    "decision": decision,
                    "champion_metrics": champion_metrics,
                    "candidate_metrics": candidate_metrics,
                    "reason": outcome_reason,
                    "alert": outcome_alert,
                    "run_id": run_id,
                    "promoted": False,
                }
            )

        all_gates_passed = all(item["decision"].promoted for item in pending_results)
        if apply_promotion and all_gates_passed:
            _promote_pair(
                client,
                pending_results,
                tracking_uri=tracking_uri,
                api_base_url=api_base_url or "",
                api_admin_token=api_admin_token or "",
            )
            for item in pending_results:
                item["promoted"] = True
                item["reason"]["status"] = "promoted"
                item["alert"] = _alert(
                    device_id=device_id,
                    alert_type="MODEL_RETRAINED",
                    severity="info",
                    message=(
                        f"{item['horizon']} model promoted to v{item['challenger_version']}; "
                        f"holdout MAE {item['candidate_metrics']['mae']:.2f} pp."
                    ),
                    payload={
                        "event_id": item["event_id"],
                        "horizon": item["horizon"],
                        "champion_before": item["champion_version"],
                        "champion_after": item["challenger_version"],
                        "champion_mae": _finite_metric(item["champion_metrics"], "mae"),
                        "challenger_mae": item["candidate_metrics"]["mae"],
                        "snapshot_sha256": snapshot.sha256,
                    },
                )
        elif apply_promotion:
            for item in pending_results:
                if item["decision"].promoted:
                    client.set_model_version_tag(
                        item["model_name"],
                        item["challenger_version"],
                        "validated",
                        "true",
                    )
                    client.set_model_version_tag(
                        item["model_name"],
                        item["challenger_version"],
                        "gate_status",
                        "GATE_PASSED_WAITING_FOR_PAIRED_HORIZON",
                    )
                    item["reason"]["status"] = "waiting_for_paired_horizon"

        results: list[dict[str, Any]] = []
        for item in pending_results:
            decision = item["decision"]
            horizon = item["horizon"]
            event_id = item["event_id"]
            _finish_event(
                engine,
                event_id=event_id,
                reason=item["reason"],
                champion_version_before=item["champion_version"],
                challenger_version=item["challenger_version"],
                champion_mae=_finite_metric(item["champion_metrics"], "mae"),
                challenger_mae=_finite_metric(item["candidate_metrics"], "mae"),
                promoted=item["promoted"],
                mlflow_run_id=item["run_id"],
                alert=item["alert"],
            )
            completed.add(horizon)
            results.append(
                {
                    "horizon": horizon,
                    "event_id": event_id,
                    "challenger_version": item["challenger_version"],
                    "gate_passed": decision.promoted,
                    "promoted": item["promoted"],
                    "champion_mae": _finite_metric(item["champion_metrics"], "mae"),
                    "challenger_mae": _finite_metric(item["candidate_metrics"], "mae"),
                    "snapshot_sha256": snapshot.sha256,
                    "mlflow_run_id": item["run_id"],
                    "gate_reasons": decision.reasons,
                }
            )
        return results
    except Exception as exc:
        for horizon, event_id in event_ids.items():
            if horizon in completed:
                continue
            failure_reason = {
                **event_reasons[horizon],
                "horizon": horizon,
                "status": (
                    "promotion_state_uncertain"
                    if isinstance(exc, _PromotionRollbackError)
                    else "failed"
                ),
                "error": str(exc),
            }
            rollback_uncertain = isinstance(exc, _PromotionRollbackError)
            try:
                _finish_event(
                    engine,
                    event_id=event_id,
                    reason=failure_reason,
                    challenger_version=candidate_versions[horizon],
                    champion_mae=champion_maes[horizon],
                    challenger_mae=challenger_maes[horizon],
                    promoted=None if rollback_uncertain else False,
                    mlflow_run_id=run_ids[horizon],
                    alert=_alert(
                        device_id=device_id,
                        alert_type="RETRAIN_FAILED",
                        severity="warning",
                        message=(
                            f"{horizon} retraining failed; inspect event details before acting."
                        ),
                        payload={
                            "event_id": event_id,
                            "horizon": horizon,
                            "promotion_state_uncertain": rollback_uncertain,
                        },
                    ),
                )
                completed.add(horizon)
            except Exception as record_error:
                raise RuntimeError(
                    f"Retraining failed and event {event_id} could not be finalized: {record_error}"
                ) from exc
        raise


def _create_engine_from_environment() -> Engine:
    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("POSTGRES_PASSWORD must be set for retraining.")
    database_url = URL.create(
        "postgresql+psycopg",
        username=os.environ.get("POSTGRES_USER", "wlm_ml"),
        password=password,
        host=os.environ.get("POSTGRES_HOST", "timescaledb"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        database=os.environ.get("POSTGRES_DB", "wlm"),
    )
    return create_engine(database_url, pool_pre_ping=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Train and gate forecast challengers from telemetry."
    )
    parser.add_argument("--as-of", required=True, help="UTC data-time cutoff.")
    parser.add_argument("--device-id", default=os.environ.get("DEVICE_ID", "tank-01"))
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--snapshot-dir", default="/data/snapshots")
    parser.add_argument("--trigger", choices=("performance", "manual"), default="manual")
    parser.add_argument("--reason-json", default="{}", help="JSON object describing the trigger.")
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument(
        "--apply-promotion",
        action="store_true",
        help=(
            "Promote a passing challenger and reload the API; otherwise leave it pending approval."
        ),
    )
    args = parser.parse_args()
    try:
        reason = json.loads(args.reason_json)
    except json.JSONDecodeError as exc:
        parser.error(f"--reason-json is invalid JSON: {exc}")
    if not isinstance(reason, dict):
        parser.error("--reason-json must decode to a JSON object.")

    engine = _create_engine_from_environment()
    try:
        result = run_retraining(
            engine,
            device_id=args.device_id,
            as_of=args.as_of,
            params_path=args.params,
            snapshot_dir=args.snapshot_dir,
            trigger=args.trigger,
            trigger_reason=reason,
            mlflow_uri=args.mlflow_uri,
            api_base_url=os.environ.get("API_BASE_URL"),
            api_admin_token=os.environ.get("API_ADMIN_TOKEN"),
            apply_promotion=args.apply_promotion,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
