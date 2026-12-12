"""Exercise the data-time worker's real retraining subprocess on isolated services."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import psycopg
import yaml
from mlflow import MlflowClient
from psycopg import Connection

from wlm.data.generate_regime_change import build_regime_change_dataset
from wlm.features.forecasting import (
    GRID_STEP,
    build_forecasting_features,
    fit_consumption_profile,
)
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.monitoring.policy import RetrainPolicyConfig
from wlm.training.evaluate import compute_metrics
from wlm.training.retrain import build_retraining_boundaries
from wlm.training.split import apply_split
from wlm.training.train_forecast import HORIZONS as HORIZON_STEPS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("worker_retraining_fixture")

HORIZONS = {"6h": 6, "24h": 24}
MODEL_VERSION = "1"
WORKER_REPLAY_SEED = 20261240
POST_TRIGGER_WINDOW_START = pd.Timestamp("2026-10-18T00:00:00Z")
POST_TRIGGER_WINDOW_END = pd.Timestamp("2026-10-19T18:00:00Z")
INDEPENDENT_SEEDS = (20261242, 20261244)
INDEPENDENT_WINDOW_START = pd.Timestamp("2026-10-04T00:00:00Z")
INDEPENDENT_WINDOW_END = pd.Timestamp("2026-10-18T00:00:00Z")
COPY_MEASUREMENTS = """
COPY measurements (
    time, device_id, seq, distance_cm, level_pct, volume_l, pump_on,
    sensor_ok, rssi, source, schema_version
) FROM STDIN
"""
COPY_FORECASTS = """
COPY forecasts (
    made_at, device_id, horizon_h, target_time, pred_level_pct, model_name, model_version
) FROM STDIN
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    else:
        root = path
        files = sorted(item for item in path.rglob("*") if item.is_file())
    for file_path in files:
        digest.update(file_path.relative_to(root).as_posix().encode("utf-8"))
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _connect_fixture_db() -> Connection[Any]:
    return psycopg.connect(
        host=os.environ["FIXTURE_POSTGRES_HOST"],
        port=int(os.environ["FIXTURE_POSTGRES_PORT"]),
        dbname=os.environ["FIXTURE_POSTGRES_DB"],
        user=os.environ["FIXTURE_POSTGRES_USER"],
        password=os.environ["FIXTURE_POSTGRES_PASSWORD"],
        autocommit=True,
    )


def _register_incumbents(cache_dir: Path) -> dict[str, dict[str, Any]]:
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("wlm-forecast")
    client = MlflowClient(tracking_uri=tracking_uri)
    registered = {model.name for model in client.search_registered_models()}
    starts: dict[str, dict[str, Any]] = {}

    for horizon in HORIZONS:
        bundle_path = cache_dir / f"wlm-forecast-{horizon}"
        bundle = ForecastBundle.load(bundle_path)
        if bundle.horizon != horizon:
            raise ValueError(f"Cached model at {bundle_path} has the wrong horizon.")
        name = f"wlm-forecast-{horizon}"
        if name in registered:
            raise RuntimeError(f"Disposable registry unexpectedly already contains {name}.")
        client.create_registered_model(name)
        with mlflow.start_run(run_name=f"fixture-incumbent-{horizon}") as run:
            mlflow.log_metric("val_mae", float(bundle.metadata["val_mae"]))
            mlflow.log_param("fixture_source", "repository-local-serving-cache-v1")
            mlflow.log_artifacts(str(bundle_path), artifact_path="model_bundle")
            run_id = run.info.run_id
        version = client.create_model_version(
            name=name,
            source=f"runs:/{run_id}/model_bundle",
            run_id=run_id,
        )
        deadline = time.monotonic() + 120
        while version.status != "READY" and time.monotonic() < deadline:
            time.sleep(1)
            version = client.get_model_version(name, version.version)
        if version.status != "READY":
            raise RuntimeError(f"Incumbent {name} did not become ready in the test registry.")
        client.set_registered_model_alias(name, "champion", str(version.version))
        starts[horizon] = {
            "registered_model_name": name,
            "version": str(version.version),
            "mlflow_run_id": run_id,
            "source_uri": version.source,
            "local_bundle_sha256": _sha256(bundle_path),
            "model_file_sha256": _sha256(bundle_path / "model.joblib"),
            "validation_mae_pp": float(bundle.metadata["val_mae"]),
        }
    return starts


def _measurement_values(row: Any) -> tuple[Any, ...]:
    return (
        pd.Timestamp(row.ts).to_pydatetime(),
        str(row.device_id),
        int(row.seq),
        None if pd.isna(row.distance_cm) else float(row.distance_cm),
        None if pd.isna(row.level_pct) else float(row.level_pct),
        None if pd.isna(row.volume_l) else float(row.volume_l),
        bool(row.pump_on),
        bool(row.sensor_ok),
        None if pd.isna(row.rssi) else int(row.rssi),
        str(row.source) if row.source in {"wokwi", "replay", "synthetic"} else "synthetic",
        int(row.schema_version),
    )


def _copy_measurements(connection: Connection[Any], frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    with connection.cursor().copy(COPY_MEASUREMENTS) as copy:
        for row in frame.itertuples(index=False):
            copy.write_row(_measurement_values(row))
    return len(frame)


def _copy_forecasts(connection: Connection[Any], frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    with connection.cursor().copy(COPY_FORECASTS) as copy:
        for row in frame.itertuples(index=False):
            copy.write_row(
                (
                    pd.Timestamp(row.made_at).to_pydatetime(),
                    str(row.device_id),
                    int(row.horizon_h),
                    pd.Timestamp(row.target_time).to_pydatetime(),
                    float(row.pred_level_pct),
                    str(row.model_name),
                    str(row.model_version),
                )
            )
    return len(frame)


def _build_forecast_frames(grid: pd.DataFrame, cache_dir: Path) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for horizon in HORIZONS:
        bundle = ForecastBundle.load(cache_dir / f"wlm-forecast-{horizon}")
        features = build_forecasting_features(grid, profile=bundle.profile)
        predictions = bundle.predict(features)
        made_at = pd.to_datetime(features["time"], utc=True)
        results[horizon] = pd.DataFrame(
            {
                "made_at": made_at,
                "device_id": features["device_id"].astype(str),
                "horizon_h": HORIZONS[horizon],
                "target_time": made_at + pd.Timedelta(hours=HORIZONS[horizon]),
                "pred_level_pct": predictions,
                "model_name": bundle.model_name,
                "model_version": MODEL_VERSION,
            }
        )
    return results


def _daily_monitor_metrics(connection: Connection[Any]) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT time, metric, value, model_version, details
        FROM monitoring_metrics
        WHERE device_id = %s
          AND metric IN ('mae_6h_daily_check', 'mae_6h_rolling', 'mae_24h_rolling')
        ORDER BY time, metric
        """,
        (os.environ["DEVICE_ID"],),
    ).fetchall()
    return [
        {
            "time": row[0],
            "metric": row[1],
            "value_pp": row[2],
            "model_version": row[3],
            "details": row[4],
        }
        for row in rows
    ]


def _event_results(
    connection: Connection[Any],
    client: MlflowClient,
    starting_models: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT id, started_at, finished_at, trigger, reason, champion_before,
               challenger_version, mae_champion, mae_challenger, promoted, mlflow_run_id
        FROM retrain_events
        ORDER BY id
        """
    ).fetchall()
    results: list[dict[str, Any]] = []
    for row in rows:
        reason = row[4] if isinstance(row[4], dict) else json.loads(row[4])
        horizon = reason.get("horizon")
        status = reason.get("status")
        if status is None:
            status = (
                "rejected"
                if reason.get("gate_passed") is False
                else (
                    "gate_passed_pending_manual_approval"
                    if reason.get("gate_passed") is True
                    else "unknown"
                )
            )
        run_info: dict[str, Any] | None = None
        candidate_sha256: str | None = None
        if row[10]:
            run = client.get_run(row[10])
            run_info = {
                "run_id": row[10],
                "status": run.info.status,
                "artifact_uri": run.info.artifact_uri,
                "metrics": dict(run.data.metrics),
                "tags": dict(run.data.tags),
            }
        candidate_version = row[6]
        if horizon and candidate_version:
            model_name = f"wlm-forecast-{horizon}"
            uri = f"models:/{model_name}/{candidate_version}"
            local_path = Path(mlflow.artifacts.download_artifacts(uri))
            candidate_sha256 = _sha256(local_path)
            version_tags = dict(client.get_model_version(model_name, candidate_version).tags)
        else:
            version_tags = None
        results.append(
            {
                "event_id": row[0],
                "trigger": row[3],
                "trigger_as_of": reason.get("as_of"),
                "horizon": horizon,
                "started_at": row[1],
                "finished_at": row[2],
                "status": status,
                "gate_passed": reason.get("gate_passed"),
                "gate_reasons": reason.get("gate_reasons"),
                "gate_metrics": reason.get("gate_metrics"),
                "champion_before": (
                    starting_models[horizon]["version"] if horizon in starting_models else row[5]
                ),
                "database_champion_before": row[5],
                "challenger_version": candidate_version,
                "champion_holdout_mae_pp": row[7],
                "candidate_holdout_mae_pp": row[8],
                "promoted": row[9],
                "mlflow_run": run_info,
                "candidate_artifact_uri": (
                    f"models:/{'wlm-forecast-' + horizon}/{candidate_version}"
                    if horizon and candidate_version
                    else None
                ),
                "candidate_artifact_sha256": candidate_sha256,
                "candidate_registry_tags": version_tags,
                "snapshot_sha256": reason.get("snapshot_sha256"),
                "snapshot_rows": reason.get("snapshot_rows"),
            }
        )
    return results


def _six_hour_loss_by_day(
    *,
    events: list[dict[str, Any]],
    starting_models: dict[str, dict[str, Any]],
    params: dict[str, Any],
) -> dict[str, Any]:
    original_report_path = Path("/results/27_worker_retraining_integration_20261211.json")
    original_report = json.loads(original_report_path.read_text(encoding="utf-8"))
    original_event = next(
        event
        for event in original_report["worker_retraining"]["events"]
        if event["horizon"] == "6h"
    )
    replay_event = next(event for event in events if event["horizon"] == "6h")
    replay_run_id = replay_event["mlflow_run"]["run_id"]

    snapshot_root = Path(mlflow.artifacts.download_artifacts(f"runs:/{replay_run_id}/snapshot"))
    snapshot_files = list(snapshot_root.rglob("*.parquet"))
    if len(snapshot_files) != 1:
        raise RuntimeError(f"Expected one logged retraining snapshot, found {len(snapshot_files)}.")
    snapshot_path = snapshot_files[0]
    snapshot_sha256 = _sha256(snapshot_path)

    candidate_path = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=replay_event["candidate_artifact_uri"],
        )
    )
    candidate_bundle_sha256 = _sha256(candidate_path)
    candidate_bundle = ForecastBundle.load(candidate_path)

    champion_uri = f"models:/wlm-forecast-6h/{starting_models['6h']['version']}"
    champion_path = Path(mlflow.artifacts.download_artifacts(artifact_uri=champion_uri))
    champion_bundle_sha256 = _sha256(champion_path)
    champion_bundle = ForecastBundle.load(champion_path)

    retrain_params = params.get("retrain", {})
    split_params = params.get("split", {})
    split_days = split_params.get("days")
    if not isinstance(split_days, list) or len(split_days) < 2:
        raise ValueError("params.split.days must include a validation duration.")
    as_of = replay_event["trigger_as_of"]
    train_days = int(retrain_params.get("train_window_days", 60))
    validation_days = int(split_days[1])
    holdout_days = int(retrain_params.get("holdout_days", 2))
    snapshot_boundaries = build_retraining_boundaries(
        as_of,
        train_window_days=train_days,
        validation_days=validation_days,
        holdout_days=holdout_days,
    )
    six_hour_boundaries = build_retraining_boundaries(
        as_of,
        train_window_days=train_days,
        validation_days=validation_days,
        holdout_days=holdout_days,
        max_horizon_steps=HORIZON_STEPS["6h"],
    )
    grid = resample_to_grid(pd.read_parquet(snapshot_path))
    candidate_profile = fit_consumption_profile(
        grid,
        train_start=snapshot_boundaries.train_start,
        train_end=snapshot_boundaries.val_start - GRID_STEP,
    )
    candidate_features = build_forecasting_features(grid, profile=candidate_profile)
    candidate_features = candidate_features.loc[candidate_features["level"].notna()].reset_index(
        drop=True
    )
    champion_features = build_forecasting_features(grid, profile=champion_bundle.profile)
    champion_features = champion_features.loc[champion_features["level"].notna()].reset_index(
        drop=True
    )
    target_col = "target_level_6h"
    _, _, candidate_test = apply_split(
        candidate_features,
        six_hour_boundaries,
        horizon_col=target_col,
        horizon_steps=HORIZON_STEPS["6h"],
    )
    _, _, champion_test = apply_split(
        champion_features,
        six_hour_boundaries,
        horizon_col=target_col,
        horizon_steps=HORIZONS["6h"],
    )
    candidate_times = candidate_test["time"].reset_index(drop=True)
    champion_times = champion_test["time"].reset_index(drop=True)
    if not candidate_times.equals(champion_times):
        raise RuntimeError("Candidate and incumbent holdout forecast origins do not match.")
    actual = candidate_test[target_col].to_numpy(dtype=float)
    champion_actual = champion_test[target_col].to_numpy(dtype=float)
    if not np.allclose(actual, champion_actual):
        raise RuntimeError("Candidate and incumbent holdout targets do not match.")

    candidate_predictions = candidate_bundle.predict(candidate_test)
    champion_predictions = champion_bundle.predict(champion_test)
    if not np.isfinite(candidate_predictions).all() or not np.isfinite(champion_predictions).all():
        raise RuntimeError("A holdout model produced non-finite predictions.")
    origins = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(candidate_times, utc=True),
            "actual": actual,
            "candidate_prediction": candidate_predictions,
            "incumbent_prediction": champion_predictions,
        }
    )
    origins["candidate_error"] = origins["candidate_prediction"] - origins["actual"]
    origins["incumbent_error"] = origins["incumbent_prediction"] - origins["actual"]
    origins["candidate_abs_error"] = origins["candidate_error"].abs()
    origins["incumbent_abs_error"] = origins["incumbent_error"].abs()

    candidate_metrics = compute_metrics(actual, candidate_predictions)
    incumbent_metrics = compute_metrics(actual, champion_predictions)
    total_origins = len(origins)
    total_mae_loss = candidate_metrics["mae"] - incumbent_metrics["mae"]
    by_day: list[dict[str, Any]] = []
    for day, group in origins.groupby(origins["issue_time"].dt.strftime("%Y-%m-%d"), sort=True):
        count = len(group)
        candidate_mae = float(group["candidate_abs_error"].mean())
        incumbent_mae = float(group["incumbent_abs_error"].mean())
        mae_loss = candidate_mae - incumbent_mae
        contribution = mae_loss * count / total_origins
        by_day.append(
            {
                "utc_issue_day": day,
                "forecast_origins": count,
                "incumbent_mae_pp": incumbent_mae,
                "candidate_mae_pp": candidate_mae,
                "candidate_minus_incumbent_mae_pp": mae_loss,
                "contribution_to_overall_mae_loss_pp": contribution,
                "share_of_overall_mae_loss_pct": (
                    100.0 * contribution / total_mae_loss if total_mae_loss else None
                ),
                "incumbent_signed_bias_pp": float(group["incumbent_error"].mean()),
                "candidate_signed_bias_pp": float(group["candidate_error"].mean()),
            }
        )

    expected_gate_metrics = original_event["gate_metrics"]
    original_candidate_sha256 = original_event["candidate_artifact_sha256"]
    original_snapshot_sha256 = original_event["snapshot_sha256"]
    original_incumbent_sha256 = original_report["starting_models"]["6h"]["local_bundle_sha256"]
    metric_matches = (
        math.isclose(
            candidate_metrics["mae"],
            float(expected_gate_metrics["challenger_mae"]),
            abs_tol=1e-6,
        )
        and math.isclose(
            incumbent_metrics["mae"],
            float(expected_gate_metrics["champion_mae"]),
            abs_tol=1e-6,
        )
        and math.isclose(
            candidate_metrics["bias"],
            -float(expected_gate_metrics["challenger_bias"]),
            abs_tol=1e-6,
        )
    )
    exact_replay = (
        snapshot_sha256 == original_snapshot_sha256
        and candidate_bundle_sha256 == original_candidate_sha256
        and champion_bundle_sha256 == original_incumbent_sha256
        and metric_matches
    )
    return {
        "development_only": True,
        "grouping": "UTC forecast issue day; no pump-cycle grouping",
        "signed_error_convention": "prediction minus actual; positive means overprediction",
        "original_worker_run_id": original_event["mlflow_run"]["run_id"],
        "replay_worker_run_id": replay_run_id,
        "matched_origins": total_origins,
        "overall": {
            "incumbent_mae_pp": incumbent_metrics["mae"],
            "candidate_mae_pp": candidate_metrics["mae"],
            "candidate_minus_incumbent_mae_pp": total_mae_loss,
            "incumbent_signed_bias_pp": incumbent_metrics["bias"],
            "candidate_signed_bias_pp": candidate_metrics["bias"],
            "contribution_sum_matches_overall_loss": math.isclose(
                sum(item["contribution_to_overall_mae_loss_pp"] for item in by_day),
                total_mae_loss,
                abs_tol=1e-9,
            ),
        },
        "reproduction_check": {
            "snapshot_sha256_matches_original": snapshot_sha256 == original_snapshot_sha256,
            "candidate_bundle_sha256_matches_original": (
                candidate_bundle_sha256 == original_candidate_sha256
            ),
            "incumbent_bundle_sha256_matches_original": (
                champion_bundle_sha256 == original_incumbent_sha256
            ),
            "holdout_metrics_match_original": metric_matches,
            "per_origin_reproduction_verified": exact_replay,
            "original_candidate_bundle_sha256": original_candidate_sha256,
            "replay_candidate_bundle_sha256": candidate_bundle_sha256,
            "original_snapshot_sha256": original_snapshot_sha256,
            "replay_snapshot_sha256": snapshot_sha256,
        },
        "by_utc_issue_day": by_day,
    }


def _six_hour_post_trigger_cycle_evaluation(
    *,
    scenario: pd.DataFrame,
    events: list[dict[str, Any]],
    starting_models: dict[str, dict[str, Any]],
    window_start: pd.Timestamp = POST_TRIGGER_WINDOW_START,
    window_end: pd.Timestamp = POST_TRIGGER_WINDOW_END,
    scenario_seed: int = WORKER_REPLAY_SEED,
    check_previous_window: bool = True,
    freshness_scope: str = (
        "Unscored tail of the same deterministic 21-day scenario; "
        "not an independent random-seed replication."
    ),
) -> dict[str, Any]:
    if window_end <= window_start:
        raise ValueError("The fixed evaluation window end must be after its start.")
    original_report = json.loads(
        Path("/results/27_worker_retraining_integration_20261211.json").read_text(encoding="utf-8")
    )
    previous_window_end = None
    if check_previous_window:
        previous_evaluation = json.loads(
            Path("/results/26_development_retraining_regime_change_20261211.json").read_text(
                encoding="utf-8"
            )
        )
        previous_window_end = pd.Timestamp(
            previous_evaluation["candidate"]["later_window_definition"]["end_exclusive"]
        ).tz_convert("UTC")
    if previous_window_end is not None and window_start < previous_window_end:
        raise ValueError("The predeclared evaluation window overlaps the prior scored window.")

    original_event = next(
        event
        for event in original_report["worker_retraining"]["events"]
        if event["horizon"] == "6h"
    )
    replay_event = next(event for event in events if event["horizon"] == "6h")
    trigger_time = pd.Timestamp(replay_event["trigger_as_of"]).tz_convert("UTC")
    if window_start <= trigger_time:
        raise ValueError("The predeclared evaluation window must be post-trigger.")

    candidate_path = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=replay_event["candidate_artifact_uri"],
        )
    )
    candidate_bundle_sha256 = _sha256(candidate_path)
    candidate_bundle = ForecastBundle.load(candidate_path)
    champion_path = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/wlm-forecast-6h/{starting_models['6h']['version']}",
        )
    )
    champion_bundle_sha256 = _sha256(champion_path)
    champion_bundle = ForecastBundle.load(champion_path)
    candidate_hash_matches = candidate_bundle_sha256 == original_event["candidate_artifact_sha256"]
    incumbent_hash_matches = (
        champion_bundle_sha256 == original_report["starting_models"]["6h"]["local_bundle_sha256"]
    )
    if not candidate_hash_matches or not incumbent_hash_matches:
        raise RuntimeError(
            "The frozen candidate/incumbent artifacts do not match the original run."
        )
    active_champion = MlflowClient().get_registered_model("wlm-forecast-6h").aliases.get("champion")
    if active_champion != starting_models["6h"]["version"]:
        raise RuntimeError("The 6h incumbent champion changed before post-trigger scoring.")

    raw_scenario = scenario.copy()
    raw_scenario["ts"] = pd.to_datetime(raw_scenario["ts"], utc=True, errors="raise")
    raw_scenario = raw_scenario.sort_values("ts").reset_index(drop=True)
    observed_through = pd.Timestamp(raw_scenario["ts"].max())
    grid = resample_to_grid(raw_scenario)

    def evaluation_rows(bundle: ForecastBundle) -> pd.DataFrame:
        features = build_forecasting_features(grid, profile=bundle.profile)
        features = features.loc[features["level"].notna()]
        return features.loc[
            features["time"].ge(window_start)
            & features["time"].lt(window_end)
            & features["target_level_6h"].notna()
        ].copy()

    candidate_rows = evaluation_rows(candidate_bundle)
    incumbent_rows = evaluation_rows(champion_bundle)
    candidate_times = pd.to_datetime(candidate_rows["time"], utc=True).reset_index(drop=True)
    incumbent_times = pd.to_datetime(incumbent_rows["time"], utc=True).reset_index(drop=True)
    if not candidate_times.equals(incumbent_times):
        raise RuntimeError("Candidate and incumbent post-trigger origins do not match.")
    if candidate_rows.empty:
        raise ValueError("No matured post-trigger origins are available in the predeclared window.")
    actual = candidate_rows["target_level_6h"].to_numpy(dtype=float)
    incumbent_actual = incumbent_rows["target_level_6h"].to_numpy(dtype=float)
    if not np.allclose(actual, incumbent_actual):
        raise RuntimeError("Candidate and incumbent post-trigger targets do not match.")
    candidate_predictions = candidate_bundle.predict(candidate_rows)
    incumbent_predictions = champion_bundle.predict(incumbent_rows)
    if not np.isfinite(candidate_predictions).all() or not np.isfinite(incumbent_predictions).all():
        raise RuntimeError("A post-trigger model produced non-finite predictions.")

    target_times = candidate_times + pd.Timedelta(hours=HORIZONS["6h"])
    latest_target_time = pd.Timestamp(target_times.max())
    if latest_target_time > observed_through:
        raise ValueError("The selected evaluation window includes an immature six-hour target.")
    origins = pd.DataFrame(
        {
            "issue_time": candidate_times,
            "target_time": target_times,
            "actual": actual,
            "candidate_prediction": candidate_predictions,
            "incumbent_prediction": incumbent_predictions,
        }
    )
    origins["candidate_error"] = origins["candidate_prediction"] - origins["actual"]
    origins["incumbent_error"] = origins["incumbent_prediction"] - origins["actual"]
    origins["candidate_abs_error"] = origins["candidate_error"].abs()
    origins["incumbent_abs_error"] = origins["incumbent_error"].abs()

    pump = raw_scenario["pump_on"].fillna(False).to_numpy(dtype=bool)
    pump_starts = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
    pump_stops = np.flatnonzero(~pump & np.r_[False, pump[:-1]])
    pump_times = pd.DatetimeIndex(raw_scenario["ts"])
    pump_cycles: list[dict[str, Any]] = []
    for cycle_number, start_index in enumerate(pump_starts, start=1):
        later_stops = pump_stops[pump_stops > start_index]
        stop_index = int(later_stops[0]) if len(later_stops) else len(pump)
        pump_cycles.append(
            {
                "cycle_id": f"pump-{cycle_number:03d}",
                "start_time": pump_times[start_index],
                "end_time": (
                    pump_times[stop_index]
                    if stop_index < len(pump_times)
                    else pump_times[-1] + pd.Timedelta(minutes=1)
                ),
            }
        )

    cycle_by_id = {cycle["cycle_id"]: cycle for cycle in pump_cycles}
    group_ids: list[str] = []
    group_types: dict[str, str] = {}
    for issue_time, target_time in zip(origins["issue_time"], origins["target_time"], strict=True):
        matching_cycles = [
            cycle
            for cycle in pump_cycles
            if cycle["end_time"] > issue_time and cycle["start_time"] < target_time
        ]
        if matching_cycles:
            group_id = matching_cycles[0]["cycle_id"]
            group_types[group_id] = "pump_cycle_intersecting_6h_horizon"
        else:
            group_id = f"no_pump_cycle_{issue_time.strftime('%Y%m%d')}"
            group_types[group_id] = "no_pump_cycle_in_horizon_by_UTC_day"
        group_ids.append(group_id)
    origins["group_id"] = group_ids

    candidate_metrics = compute_metrics(actual, candidate_predictions)
    incumbent_metrics = compute_metrics(actual, incumbent_predictions)
    overall_mae_delta = candidate_metrics["mae"] - incumbent_metrics["mae"]
    total_origins = len(origins)
    by_cycle: list[dict[str, Any]] = []
    for group_id, group in origins.groupby("group_id", sort=True):
        count = len(group)
        candidate_mae = float(group["candidate_abs_error"].mean())
        incumbent_mae = float(group["incumbent_abs_error"].mean())
        mae_delta = candidate_mae - incumbent_mae
        contribution = mae_delta * count / total_origins
        cycle = cycle_by_id.get(group_id)
        by_cycle.append(
            {
                "group_id": group_id,
                "group_type": group_types[group_id],
                "forecast_origins": count,
                "issue_start": group["issue_time"].min().isoformat(),
                "issue_end": group["issue_time"].max().isoformat(),
                "incumbent_mae_pp": incumbent_mae,
                "candidate_mae_pp": candidate_mae,
                "candidate_minus_incumbent_mae_pp": mae_delta,
                "contribution_to_overall_mae_delta_pp": contribution,
                "share_of_overall_mae_delta_pct": (
                    100.0 * contribution / overall_mae_delta if overall_mae_delta else None
                ),
                "incumbent_signed_bias_pp": float(group["incumbent_error"].mean()),
                "candidate_signed_bias_pp": float(group["candidate_error"].mean()),
                "pump_cycle_start": cycle["start_time"].isoformat() if cycle else None,
                "pump_cycle_end": cycle["end_time"].isoformat() if cycle else None,
            }
        )

    aggregate_by_forecast_regime: list[dict[str, Any]] = []
    for group_type in (
        "pump_cycle_intersecting_6h_horizon",
        "no_pump_cycle_in_horizon_by_UTC_day",
    ):
        groups = [item for item in by_cycle if item["group_type"] == group_type]
        group_origins = sum(item["forecast_origins"] for item in groups)
        if not group_origins:
            continue

        def weighted_mean(metric: str) -> float:
            return sum(item[metric] * item["forecast_origins"] for item in groups) / group_origins

        aggregate_by_forecast_regime.append(
            {
                "group_type": group_type,
                "groups": len(groups),
                "forecast_origins": group_origins,
                "incumbent_mae_pp": weighted_mean("incumbent_mae_pp"),
                "candidate_mae_pp": weighted_mean("candidate_mae_pp"),
                "candidate_minus_incumbent_mae_pp": (
                    weighted_mean("candidate_mae_pp") - weighted_mean("incumbent_mae_pp")
                ),
                "incumbent_signed_bias_pp": weighted_mean("incumbent_signed_bias_pp"),
                "candidate_signed_bias_pp": weighted_mean("candidate_signed_bias_pp"),
                "candidate_losing_groups": sum(
                    item["candidate_minus_incumbent_mae_pp"] > 0 for item in groups
                ),
                "candidate_winning_groups": sum(
                    item["candidate_minus_incumbent_mae_pp"] < 0 for item in groups
                ),
            }
        )

    candidate_parameters = candidate_bundle.model.get_params()
    incumbent_parameters = champion_bundle.model.get_params()
    candidate_training_run = MlflowClient().get_run(replay_event["mlflow_run"]["run_id"])
    parameter_changes = {
        name: {
            "incumbent": incumbent_parameters.get(name),
            "candidate": candidate_parameters.get(name),
        }
        for name in sorted(set(incumbent_parameters) | set(candidate_parameters))
        if incumbent_parameters.get(name) != candidate_parameters.get(name)
    }
    incumbent_features = set(champion_bundle.feature_cols)
    candidate_features = set(candidate_bundle.feature_cols)
    model_artifact_comparison = {
        "incumbent_model_class": type(champion_bundle.model).__name__,
        "candidate_model_class": type(candidate_bundle.model).__name__,
        "incumbent_feature_set_hash": champion_bundle.metadata.get("feature_set_hash"),
        "candidate_feature_set_hash": candidate_bundle.metadata.get("feature_set_hash"),
        "incumbent_feature_count": len(incumbent_features),
        "candidate_feature_count": len(candidate_features),
        "candidate_added_features": sorted(candidate_features - incumbent_features),
        "candidate_removed_features": sorted(incumbent_features - candidate_features),
        "changed_model_parameters": parameter_changes,
        "incumbent_best_model_name": champion_bundle.metadata.get("best_model_name"),
        "candidate_best_model_name": candidate_training_run.data.params.get("best_model"),
        "candidate_bias_blend_weight": candidate_bundle.metadata.get("bias_blend_weight"),
        "candidate_training_snapshot_sha256": candidate_bundle.metadata.get("snapshot_sha256"),
        "causal_attribution_established": False,
    }

    return {
        "development_only": True,
        "window_selection": {
            "issue_start_inclusive": window_start.isoformat(),
            "issue_end_exclusive": window_end.isoformat(),
            "selected_before_scoring": True,
            "prior_scored_window_end_exclusive": (
                previous_window_end.isoformat() if previous_window_end is not None else None
            ),
            "post_trigger": window_start > trigger_time,
            "trigger_time": trigger_time.isoformat(),
            "target_horizon_hours": HORIZONS["6h"],
            "latest_scored_target_time": latest_target_time.isoformat(),
            "observations_available_through": observed_through.isoformat(),
            "all_targets_matured": latest_target_time <= observed_through,
            "scenario_seed": scenario_seed,
            "freshness_scope": freshness_scope,
        },
        "frozen_models": {
            "incumbent_version": starting_models["6h"]["version"],
            "incumbent_run_id": starting_models["6h"]["mlflow_run_id"],
            "incumbent_artifact_sha256": champion_bundle_sha256,
            "active_champion_after_retraining": active_champion,
            "candidate_version": replay_event["challenger_version"],
            "candidate_original_run_id": original_event["mlflow_run"]["run_id"],
            "candidate_replay_run_id": replay_event["mlflow_run"]["run_id"],
            "candidate_artifact_sha256": candidate_bundle_sha256,
            "candidate_hash_matches_original": candidate_hash_matches,
            "incumbent_hash_matches_original": incumbent_hash_matches,
        },
        "worker_gate_decision": {
            "status": replay_event["status"],
            "gate_passed": replay_event["gate_passed"],
            "promoted": replay_event["promoted"],
        },
        "promotion_attempted": False,
        "gate_configuration_changed": False,
        "matched_origins": total_origins,
        "overall": {
            "incumbent_mae_pp": incumbent_metrics["mae"],
            "candidate_mae_pp": candidate_metrics["mae"],
            "candidate_minus_incumbent_mae_pp": overall_mae_delta,
            "incumbent_signed_bias_pp": incumbent_metrics["bias"],
            "candidate_signed_bias_pp": candidate_metrics["bias"],
            "contribution_sum_matches_overall_delta": math.isclose(
                sum(item["contribution_to_overall_mae_delta_pp"] for item in by_cycle),
                overall_mae_delta,
                abs_tol=1e-9,
            ),
        },
        "grouping_method": (
            "Assign each origin to the first actual pump-on episode intersecting its "
            "six-hour horizon; origins with no such episode are grouped by UTC issue day."
        ),
        "pump_activity_used_only_for_post_prediction_grouping": True,
        "signed_error_convention": "prediction minus actual; positive means overprediction",
        "aggregate_by_forecast_regime": aggregate_by_forecast_regime,
        "model_artifact_comparison": model_artifact_comparison,
        "by_pump_cycle": by_cycle,
    }


def _independent_seed_replication(
    *,
    baseline: pd.DataFrame,
    params: dict[str, Any],
    events: list[dict[str, Any]],
    starting_models: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    original_report = json.loads(
        Path("/results/27_worker_retraining_integration_20261211.json").read_text(encoding="utf-8")
    )
    previous_evaluation = json.loads(
        Path("/results/26_development_retraining_regime_change_20261211.json").read_text(
            encoding="utf-8"
        )
    )
    prior_seeds = {
        int(original_report["scenario"]["seed"]),
        int(previous_evaluation["scenario"]["generator_seed"]),
        int(previous_evaluation["scenario"]["segment_seed"]),
    }
    all_seeds = {value for seed in INDEPENDENT_SEEDS for value in (seed, seed + 1)}
    if len(set(INDEPENDENT_SEEDS)) != len(INDEPENDENT_SEEDS):
        raise ValueError("Independent scenario seeds must be unique.")
    if prior_seeds.intersection(all_seeds):
        raise ValueError("An independent generator or segment seed was used in prior reports.")

    results: list[dict[str, Any]] = []
    for seed in INDEPENDENT_SEEDS:
        scenario_params = dict(params)
        scenario_params["generator"] = {
            **params["generator"],
            "seed": seed,
        }
        scenario = build_regime_change_dataset(
            baseline,
            scenario_params,
            days=21,
            consumption_multiplier=2.5,
            morning_shift_hours=1.5,
            evening_peak_multiplier=1.3,
            night_usage_share=0.04,
        )
        evaluation = _six_hour_post_trigger_cycle_evaluation(
            scenario=scenario,
            events=events,
            starting_models=starting_models,
            window_start=INDEPENDENT_WINDOW_START,
            window_end=INDEPENDENT_WINDOW_END,
            scenario_seed=seed,
            check_previous_window=False,
            freshness_scope=(
                "Independent simulator generator seed with fixed settings and issue window; "
                "future pump activity is used only for post-prediction grouping."
            ),
        )
        results.append(
            {
                "generator_seed": seed,
                "segment_seed": seed + 1,
                "evaluation": evaluation,
            }
        )

    model_comparisons = [result["evaluation"]["model_artifact_comparison"] for result in results]
    model_comparison = model_comparisons[0]
    if any(comparison != model_comparison for comparison in model_comparisons[1:]):
        raise RuntimeError("The frozen candidate/incumbent artifacts changed between seeds.")
    regime_summaries: list[dict[str, Any]] = []
    for result in results:
        evaluation = result["evaluation"]
        summary: dict[str, Any] = {"generator_seed": result["generator_seed"]}
        for group in evaluation.pop("aggregate_by_forecast_regime"):
            group_type = group.pop("group_type")
            summary[group_type] = group
        evaluation.pop("model_artifact_comparison")
        regime_summaries.append(summary)

    return {
        "experiment": "independent_seed_6h_retraining_candidate_replication",
        "development_only": True,
        "seed_selection": {
            "seeds": list(INDEPENDENT_SEEDS),
            "segment_seeds": [seed + 1 for seed in INDEPENDENT_SEEDS],
            "prior_report_seeds_excluded": sorted(prior_seeds),
            "fixed_before_scoring": True,
        },
        "simulator_settings": {
            "scenario_days": 21,
            "consumption_multiplier": 2.5,
            "morning_shift_hours": 1.5,
            "evening_peak_multiplier": 1.3,
            "night_usage_share": 0.04,
        },
        "fixed_issue_window": {
            "start_inclusive": INDEPENDENT_WINDOW_START.isoformat(),
            "end_exclusive": INDEPENDENT_WINDOW_END.isoformat(),
            "selected_before_scoring": True,
            "same_window_for_all_seeds": True,
        },
        "models_frozen_across_seeds": True,
        "promotion_attempted": False,
        "gate_configuration_changed": False,
        "pump_activity_used_only_for_post_prediction_grouping": True,
        "candidate_artifact_comparison": model_comparison,
        "aggregate_by_forecast_regime_by_seed": regime_summaries,
        "results_by_seed": results,
    }


def _wait_for_daily_check(
    connection: Connection[Any], *, expected_as_of: datetime, timeout_seconds: int = 120
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        row = connection.execute(
            """
            SELECT 1
            FROM monitoring_metrics
            WHERE device_id = %s
              AND metric = 'mae_6h_daily_check'
              AND model_version = %s
              AND time = %s
            LIMIT 1
            """,
            (os.environ["DEVICE_ID"], MODEL_VERSION, expected_as_of),
        ).fetchone()
        if row is not None:
            return
        time.sleep(1)
    raise TimeoutError(
        f"Worker did not persist its daily policy check at {expected_as_of.isoformat()}."
    )


def _wait_for_retraining(connection: Connection[Any], *, as_of: datetime) -> bool:
    deadline = time.monotonic() + int(os.environ.get("RETRAIN_TIMEOUT_SECONDS", "1800")) + 60
    while time.monotonic() < deadline:
        row = connection.execute(
            """
            SELECT count(*), count(*) FILTER (WHERE finished_at IS NOT NULL)
            FROM retrain_events
            WHERE trigger = 'performance'
              AND reason->>'as_of' = %s
            """,
            (pd.Timestamp(as_of).isoformat(),),
        ).fetchone()
        if row[0] == 2 and row[1] == 2:
            return True
        time.sleep(2)
    raise TimeoutError(f"Worker retraining did not finish for trigger time {as_of.isoformat()}.")


def _policy_trigger_expected(
    connection: Connection[Any],
    *,
    as_of: datetime,
    reference_mae: float,
    params: dict[str, Any],
) -> bool:
    config = RetrainPolicyConfig.from_params(params)
    threshold = max(
        config.threshold_ratio * reference_mae,
        reference_mae + config.threshold_abs_pp,
    )
    rows = connection.execute(
        """
        SELECT time, value
        FROM monitoring_metrics
        WHERE device_id = %s
          AND metric = 'mae_6h_daily_check'
          AND model_version = %s
          AND time <= %s
        ORDER BY time DESC
        LIMIT %s
        """,
        (
            os.environ["DEVICE_ID"],
            MODEL_VERSION,
            as_of,
            config.consecutive_checks,
        ),
    ).fetchall()
    if len(rows) < config.consecutive_checks:
        return False
    latest_time = rows[0][0]
    if latest_time != as_of or any(value <= threshold for _, value in rows):
        return False
    if config.consecutive_checks > 1:
        previous_time = rows[1][0]
        if latest_time - previous_time != config.check_interval:
            return False
    return True


def run_fixture() -> dict[str, Any]:
    params_path = Path(os.environ["PARAMS_PATH"])
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    params["generator"]["seed"] = WORKER_REPLAY_SEED
    baseline_path = Path("/fixture/historical_90d.parquet")
    cache_dir = Path("/fixture/serving_cache")
    baseline = pd.read_parquet(baseline_path)
    scenario = build_regime_change_dataset(
        baseline,
        params,
        days=21,
        consumption_multiplier=2.5,
        morning_shift_hours=1.5,
        evening_peak_multiplier=1.3,
        night_usage_share=0.04,
    )
    scenario["ts"] = pd.to_datetime(scenario["ts"], utc=True, errors="raise")
    scenario_start = pd.Timestamp(params["generator"]["start_time"]).tz_convert("UTC")
    scenario_start += pd.Timedelta(days=int(params["generator"]["days"]))
    scenario_end = scenario_start + pd.Timedelta(days=21)
    grid = resample_to_grid(scenario)
    forecast_frames = _build_forecast_frames(grid, cache_dir)
    initial_models = _register_incumbents(cache_dir)
    baseline_end = scenario_start.floor("min")
    baseline_rows = scenario.loc[scenario["ts"].lt(scenario_start)].copy()

    with _connect_fixture_db() as fixture_connection:
        with fixture_connection.transaction():
            inserted_measurements = _copy_measurements(fixture_connection, baseline_rows)
            for horizon, forecasts in forecast_frames.items():
                cutoff = baseline_end.floor("15min")
                eligible = forecasts.loc[forecasts["made_at"].lt(scenario_start)]
                eligible = eligible.loc[eligible["made_at"].le(cutoff)]
                _copy_forecasts(fixture_connection, eligible)

        daily_check_times: list[dict[str, Any]] = []
        prior_boundary = scenario_start - pd.Timedelta(minutes=1)
        for day in range(21):
            boundary = scenario_start + pd.Timedelta(days=day + 1)
            new_measurements = scenario.loc[
                scenario["ts"].gt(prior_boundary) & scenario["ts"].le(boundary)
            ].copy()
            with fixture_connection.transaction():
                inserted_measurements += _copy_measurements(fixture_connection, new_measurements)
                latest_actual = pd.Timestamp(new_measurements["ts"].max()).floor("15min")
                for horizon, forecasts in forecast_frames.items():
                    due = forecasts.loc[
                        forecasts["made_at"].gt(prior_boundary)
                        & forecasts["made_at"].le(latest_actual)
                    ]
                    _copy_forecasts(fixture_connection, due)
            prior_boundary = boundary

            logger.info(
                "Running isolated worker monitor at data-time boundary %s (%d new rows)",
                boundary.isoformat(),
                len(new_measurements),
            )
            latest_actual = fixture_connection.execute(
                "SELECT max(time) FROM measurements WHERE device_id = %s",
                (os.environ["DEVICE_ID"],),
            ).fetchone()[0]
            _wait_for_daily_check(
                fixture_connection,
                expected_as_of=latest_actual,
            )
            with fixture_connection.transaction():
                metrics = _daily_monitor_metrics(fixture_connection)
                current = [
                    item for item in metrics if item["time"] >= boundary - pd.Timedelta(minutes=2)
                ]
                daily_check_times.append(
                    {
                        "requested_boundary": boundary,
                        "latest_measurement_time": latest_actual,
                        "new_measurement_rows": len(new_measurements),
                        "rolling_metrics_at_check": current,
                    }
                )
            if any(
                item["metric"] == "mae_6h_daily_check"
                for item in daily_check_times[-1]["rolling_metrics_at_check"]
            ):
                logger.info("Worker persisted daily policy check at %s", boundary.isoformat())
            if _policy_trigger_expected(
                fixture_connection,
                as_of=latest_actual,
                reference_mae=initial_models["6h"]["validation_mae_pp"],
                params=params,
            ):
                logger.info(
                    "Policy threshold and consecutive checks satisfied; waiting for worker."
                )
                _wait_for_retraining(fixture_connection, as_of=latest_actual)
                logger.info("Worker-launched retraining has completed.")
                break

        with fixture_connection.transaction():
            measurements_count = fixture_connection.execute(
                "SELECT count(*) FROM measurements"
            ).fetchone()[0]
            replay_through = fixture_connection.execute(
                "SELECT max(time) FROM measurements WHERE device_id = %s",
                (os.environ["DEVICE_ID"],),
            ).fetchone()[0]
            forecast_count = fixture_connection.execute(
                "SELECT count(*) FROM forecasts"
            ).fetchone()[0]
            matured = fixture_connection.execute(
                """
                SELECT horizon_h, count(*)
                FROM forecast_errors
                WHERE device_id = %s
                  AND target_time >= %s
                  AND target_time <= (SELECT max(time) FROM measurements WHERE device_id = %s)
                GROUP BY horizon_h
                ORDER BY horizon_h
                """,
                (os.environ["DEVICE_ID"], scenario_start, os.environ["DEVICE_ID"]),
            ).fetchall()
            registry_client = MlflowClient()
            events = _event_results(fixture_connection, registry_client, initial_models)
            daily_metrics = _daily_monitor_metrics(fixture_connection)

    independent_seed_results = _independent_seed_replication(
        baseline=baseline,
        params=params,
        events=events,
        starting_models=initial_models,
    )
    registry = MlflowClient()
    active_aliases: dict[str, dict[str, Any]] = {}
    for horizon in HORIZONS:
        name = f"wlm-forecast-{horizon}"
        model = registry.get_registered_model(name)
        version = model.aliases.get("champion")
        active_aliases[horizon] = {
            "model_name": name,
            "champion_version": version,
            "champion_run_id": (
                registry.get_model_version(name, version).run_id if version is not None else None
            ),
            "unchanged_from_start": version == initial_models[horizon]["version"],
        }

    trigger_events = [event for event in events if event["trigger"] == "performance"]
    trigger_times = sorted({event["trigger_as_of"] for event in trigger_events})
    gate_by_horizon = {
        event["horizon"]: event["gate_passed"]
        for event in trigger_events
        if event["horizon"] is not None
    }
    all_horizons_evaluated = set(gate_by_horizon) == set(HORIZONS)
    both_gates_passed = all_horizons_evaluated and all(
        gate_by_horizon[horizon] is True for horizon in HORIZONS
    )
    any_gate_failed = any(value is False for value in gate_by_horizon.values())
    failed_horizons = sorted(
        horizon for horizon, passed in gate_by_horizon.items() if passed is False
    )
    passed_horizons = sorted(
        horizon for horizon, passed in gate_by_horizon.items() if passed is True
    )
    report = {
        "experiment": "isolated_running_worker_retraining_integration",
        "generated_at_utc": datetime.now(timezone.utc),
        "scenario": {
            "fixture_source": "existing development regime-change scenario",
            "start": scenario_start,
            "planned_end_exclusive": scenario_end,
            "data_released_through": replay_through,
            "replay_stopped_after_worker_retraining_completed": True,
            "shift_days_released": (replay_through - scenario_start).total_seconds() / 86400,
            "days": 21,
            "seed": WORKER_REPLAY_SEED,
            "consumption_multiplier": 2.5,
            "morning_shift_hours": 1.5,
            "evening_peak_multiplier": 1.3,
            "night_usage_share": 0.04,
            "measurements_released_incrementally": True,
            "outcome_maturity": (
                "forecast_errors is a view joining forecast targets to measurements; "
                "each daily worker call saw only measurements inserted through that data time"
            ),
        },
        "isolation": {
            "compose_project": os.environ.get("COMPOSE_PROJECT_NAME", "unique-per-run-project"),
            "no_host_ports_published": True,
            "network_internal_no_egress": True,
            "workspace_env_file_used": False,
            "dummy_credentials_only": True,
            "telegram_enabled": False,
            "sealed_evaluation_used": False,
            "production_database_or_registry_used": False,
            "promotion_requested_by_worker": False,
        },
        "starting_models": initial_models,
        "ingestion": {
            "measurement_rows_inserted": inserted_measurements,
            "forecast_rows_inserted": forecast_count,
            "total_measurements_after_run": measurements_count,
            "matured_scenario_forecast_errors_by_horizon": {
                str(horizon): count for horizon, count in matured
            },
        },
        "daily_worker_checks": daily_check_times,
        "daily_metrics": daily_metrics,
        "worker_retraining": {
            "subprocess_launched": bool(trigger_events),
            "trigger_data_times": trigger_times,
            "events": events,
            "completion_status": (
                "failed"
                if any(
                    event["status"]
                    in {"failed", "worker_subprocess_failed", "promotion_state_uncertain"}
                    for event in trigger_events
                )
                else (
                    "completed"
                    if trigger_events
                    and all(event["finished_at"] is not None for event in trigger_events)
                    else "no_completed_triggered_events"
                )
            ),
            "gate_result_by_horizon": gate_by_horizon,
            "failed_horizons": failed_horizons,
            "passed_horizons": passed_horizons,
            "both_horizon_gates_passed": both_gates_passed,
            "paired_promotion_decision": (
                "pair_rejected_one_or_more_horizon_gates_failed"
                if all_horizons_evaluated and any_gate_failed
                else (
                    "eligible_but_not_requested_by_worker"
                    if both_gates_passed
                    else "incomplete_gate_evaluation"
                )
            ),
        },
        "active_models_after": active_aliases,
        "incumbent_still_serving": all(
            details["unchanged_from_start"] for details in active_aliases.values()
        ),
        "independent_seed_replication": independent_seed_results,
    }
    return _json_value(report)


def main() -> None:
    report = run_fixture()
    result_path = Path("/results/33_worker_6h_independent_seed_replication_20261211.json")
    diagnostic = report["independent_seed_replication"]
    result_path.write_text(
        json.dumps(diagnostic, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(diagnostic, indent=2, allow_nan=False))
    logger.info("Saved integration results to %s", result_path)
    if report["worker_retraining"]["completion_status"] != "completed":
        raise SystemExit("The worker retraining subprocess did not complete successfully.")


if __name__ == "__main__":
    main()
