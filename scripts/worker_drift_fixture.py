"""Prepare and verify a single worker-path Evidently drift check."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient
from worker_retraining_fixture import (
    _build_forecast_frames,
    _connect_fixture_db,
    _copy_forecasts,
    _copy_measurements,
)

from wlm.data.generate_regime_change import build_regime_change_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.monitoring.drift import DRIFT_FEATURES
from wlm.training.split import apply_split, load_split_boundaries

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("worker_drift_fixture")

SCENARIO_DAYS = 21
GENERATOR_SEED = 20261240
CONSUMPTION_MULTIPLIER = 2.5
MORNING_SHIFT_HOURS = 1.5
EVENING_PEAK_MULTIPLIER = 1.3
NIGHT_USAGE_SHARE = 0.04
DRIFT_WINDOW_DAYS = 7
REPORT_PATH = Path("/results/29_worker_path_drift_20261211.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_report(report: dict[str, Any]) -> None:
    REPORT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


def _register_test_model(bundle_path: Path) -> dict[str, str]:
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("wlm-forecast")
    client = MlflowClient(tracking_uri=tracking_uri)
    model_name = "wlm-forecast-6h"
    if model_name in {model.name for model in client.search_registered_models()}:
        raise RuntimeError(f"Disposable registry unexpectedly already contains {model_name}.")
    client.create_registered_model(model_name)

    metadata = json.loads((bundle_path / "metadata.json").read_text(encoding="utf-8"))
    validation_mae = metadata["extra"]["val_mae"]
    with mlflow.start_run(run_name="fixture-worker-drift-v1") as run:
        mlflow.log_metric("val_mae", float(validation_mae))
        mlflow.log_param("fixture_source", "serving-cache-v1-with-reconstructed-training-reference")
        mlflow.log_artifacts(str(bundle_path), artifact_path="model_bundle")
        run_id = run.info.run_id

    version = client.create_model_version(
        name=model_name,
        source=f"runs:/{run_id}/model_bundle",
        run_id=run_id,
    )
    deadline = time.monotonic() + 120
    while version.status != "READY" and time.monotonic() < deadline:
        time.sleep(1)
        version = client.get_model_version(model_name, version.version)
    if version.status != "READY":
        raise RuntimeError("The reference-bearing test bundle did not become ready in MLflow.")
    client.set_registered_model_alias(model_name, "champion", str(version.version))
    return {
        "model_name": model_name,
        "version": str(version.version),
        "run_id": run_id,
    }


def prepare() -> dict[str, Any]:
    params_path = Path(os.environ["PARAMS_PATH"])
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(params, dict) or not isinstance(params.get("generator"), dict):
        raise ValueError("Parameters file must define a generator mapping.")
    params["generator"]["seed"] = GENERATOR_SEED

    baseline_path = Path("/fixture/historical_90d.parquet")
    source_bundle_path = Path("/fixture/serving_cache/wlm-forecast-6h")
    baseline = pd.read_parquet(baseline_path)
    source_bundle = ForecastBundle.load(source_bundle_path)
    if source_bundle.reference_features is not None:
        raise RuntimeError("The source serving-cache bundle unexpectedly has reference features.")

    boundaries = load_split_boundaries(params_path)
    baseline_features = build_forecasting_features(
        resample_to_grid(baseline),
        profile=source_bundle.profile,
    )
    train_features, _, _ = apply_split(
        baseline_features,
        boundaries,
        horizon_col="target_level_6h",
        horizon_steps=0,
    )
    reference = train_features.loc[:, list(DRIFT_FEATURES)].reset_index(drop=True)
    if reference.empty or reference.columns.has_duplicates:
        raise ValueError("Reconstructed training reference is empty or has duplicate columns.")

    scenario = build_regime_change_dataset(
        baseline,
        params,
        days=SCENARIO_DAYS,
        consumption_multiplier=CONSUMPTION_MULTIPLIER,
        morning_shift_hours=MORNING_SHIFT_HOURS,
        evening_peak_multiplier=EVENING_PEAK_MULTIPLIER,
        night_usage_share=NIGHT_USAGE_SHARE,
    )
    scenario["ts"] = pd.to_datetime(scenario["ts"], utc=True, errors="raise")
    shift_at = pd.Timestamp(params["generator"]["start_time"]).tz_convert("UTC")
    shift_at += pd.Timedelta(days=int(params["generator"]["days"]))
    as_of = shift_at + pd.Timedelta(days=DRIFT_WINDOW_DAYS)
    comparison_start = as_of - pd.Timedelta(days=DRIFT_WINDOW_DAYS)

    source_metadata = json.loads((source_bundle_path / "metadata.json").read_text(encoding="utf-8"))
    model_sha256 = _sha256(source_bundle_path / "model.joblib")
    schema_sha256 = hashlib.sha256(
        json.dumps(list(DRIFT_FEATURES), separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    with tempfile.TemporaryDirectory(prefix="wlm-worker-drift-bundle-") as temp_dir:
        test_bundle_path = Path(temp_dir) / "wlm-forecast-6h"
        shutil.copytree(source_bundle_path, test_bundle_path)
        reference.to_parquet(test_bundle_path / "reference_features.parquet", index=False)
        reference_sha256 = _sha256(test_bundle_path / "reference_features.parquet")
        metadata_path = test_bundle_path / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["extra"]["reference_manifest"] = {
            "sha256": reference_sha256,
            "rows": len(reference),
            "feature_schema": list(DRIFT_FEATURES),
            "feature_schema_sha256": schema_sha256,
            "source_baseline_sha256": _sha256(baseline_path),
            "training_window": {
                "start_inclusive": boundaries.train_start.isoformat(),
                "end_exclusive": boundaries.val_start.isoformat(),
                "target_purge_steps": 0,
                "source": (
                    "historical_90d.parquet, params.yaml train split, and the source bundle profile"
                ),
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        test_bundle = ForecastBundle.load(test_bundle_path)
        if (
            test_bundle.reference_features is None
            or list(test_bundle.reference_features.columns) != list(DRIFT_FEATURES)
            or len(test_bundle.reference_features) != len(reference)
        ):
            raise ValueError("The test bundle did not preserve its reference data and schema.")
        if _sha256(test_bundle_path / "model.joblib") != model_sha256:
            raise ValueError("The test bundle model bytes differ from the serving-cache model.")
        model_registry = _register_test_model(test_bundle_path)

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/wlm-forecast-6h/{model_registry['version']}"
    )
    registered_bundle = ForecastBundle.load(artifact_path)
    if (
        _sha256(Path(artifact_path) / "model.joblib") != model_sha256
        or _sha256(Path(artifact_path) / "reference_features.parquet") != reference_sha256
        or registered_bundle.reference_features is None
    ):
        raise ValueError("The registered MLflow bundle failed its model/reference hash checks.")

    measurements = scenario.loc[scenario["ts"].le(as_of)].copy()
    scenario_grid = resample_to_grid(scenario)
    forecast_frames = _build_forecast_frames(scenario_grid, Path("/fixture/serving_cache"))
    inserted_measurements = 0
    inserted_forecasts = 0
    with _connect_fixture_db() as connection:
        with connection.transaction():
            inserted_measurements = _copy_measurements(connection, measurements)
            for frame in forecast_frames.values():
                eligible = frame.loc[frame["made_at"].le(as_of)]
                inserted_forecasts += _copy_forecasts(connection, eligible)

    current_features = build_forecasting_features(
        resample_to_grid(measurements),
        profile=source_bundle.profile,
    )
    current_mask = (
        current_features["time"].gt(comparison_start)
        & current_features["time"].le(as_of)
        & current_features["level"].notna()
    )
    current_times = current_features.loc[current_mask, "time"]
    if current_times.empty:
        raise ValueError("The post-shift comparison window contains no feature rows.")

    reference_manifest = metadata["extra"]["reference_manifest"]
    report = {
        "experiment": "worker_path_evidently_drift_after_consumption_shift",
        "phase": "prepared",
        "source_serving_bundle": {
            "path": str(source_bundle_path),
            "model_name": source_bundle.model_name,
            "version": source_bundle.version,
            "model_sha256": model_sha256,
            "reference_features_present": False,
            "manifest_fields": sorted(source_metadata),
            "feature_set_hash": source_metadata.get("feature_set_hash"),
        },
        "test_bundle": {
            "model_sha256": model_sha256,
            "reference_sha256": reference_sha256,
            "reference_manifest": reference_manifest,
            "mlflow": model_registry,
        },
        "scenario": {
            "shift_at": shift_at.isoformat(),
            "comparison_start_exclusive": comparison_start.isoformat(),
            "comparison_end_inclusive": as_of.isoformat(),
            "scenario_end_exclusive": (shift_at + pd.Timedelta(days=SCENARIO_DAYS)).isoformat(),
            "consumption_multiplier": CONSUMPTION_MULTIPLIER,
            "morning_shift_hours": MORNING_SHIFT_HOURS,
            "evening_peak_multiplier": EVENING_PEAK_MULTIPLIER,
            "night_usage_share": NIGHT_USAGE_SHARE,
            "comparison_rows": int(len(current_times)),
            "first_feature_time": current_times.min().isoformat(),
            "last_feature_time": current_times.max().isoformat(),
        },
        "database": {
            "device_id": os.environ["DEVICE_ID"],
            "measurement_rows_inserted": inserted_measurements,
            "forecast_rows_inserted": inserted_forecasts,
        },
    }
    _save_report(report)
    return report


def verify() -> dict[str, Any]:
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Preparation manifest {REPORT_PATH} is missing.")
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if report.get("phase") != "prepared":
        raise ValueError("Worker drift fixture is not in the prepared phase.")

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    client = MlflowClient(tracking_uri=tracking_uri)
    version = report["test_bundle"]["mlflow"]["version"]
    champion = client.get_model_version_by_alias("wlm-forecast-6h", "champion")
    if str(champion.version) != version:
        raise ValueError("The tested reference-bearing model is not the active MLflow champion.")
    artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/wlm-forecast-6h/{version}"
    )
    if (
        _sha256(Path(artifact_path) / "model.joblib") != report["test_bundle"]["model_sha256"]
        or _sha256(Path(artifact_path) / "reference_features.parquet")
        != report["test_bundle"]["reference_sha256"]
    ):
        raise ValueError("The loaded MLflow model/reference hashes differ from preparation.")

    as_of = pd.Timestamp(report["scenario"]["comparison_end_inclusive"])
    report_stamp = as_of.strftime("%Y%m%dT%H%M%SZ")
    snapshot_dir = Path("/data/snapshots/evidently")
    html_path = snapshot_dir / f"drift_{report_stamp}.html"
    worker_json_path = snapshot_dir / f"drift_{report_stamp}.json"
    if not html_path.is_file() or not worker_json_path.is_file():
        raise FileNotFoundError("The worker did not emit both the Evidently HTML and JSON report.")
    worker_report = json.loads(worker_json_path.read_text(encoding="utf-8"))

    with _connect_fixture_db() as connection:
        metric = connection.execute(
            """
            SELECT value, model_version, details
            FROM monitoring_metrics
            WHERE device_id = %s AND metric = 'drift_share' AND time = %s
            """,
            (os.environ["DEVICE_ID"], as_of.to_pydatetime()),
        ).fetchone()
        retrain_events = connection.execute("SELECT count(*) FROM retrain_events").fetchone()[0]
    if metric is None:
        raise ValueError("The worker did not persist its drift-share metric.")

    expected_manifest = report["test_bundle"]["reference_manifest"]
    if (
        worker_report["model"]["name"] != "wlm-forecast-6h"
        or worker_report["model"]["version"] != version
        or worker_report["model"]["sha256"] != report["test_bundle"]["model_sha256"]
        or worker_report["reference"]["manifest"]["sha256"] != expected_manifest["sha256"]
        or worker_report["comparison"]["start_exclusive"]
        != report["scenario"]["comparison_start_exclusive"]
        or worker_report["comparison"]["end_inclusive"]
        != report["scenario"]["comparison_end_inclusive"]
        or worker_report["comparison"]["rows"] != report["scenario"]["comparison_rows"]
    ):
        raise ValueError("Worker report identity, data windows, or row count failed verification.")

    drift = worker_report["result"]
    feature_results = drift["feature_results"]
    if (
        drift["n_tested"] != len(DRIFT_FEATURES)
        or len(feature_results) != len(DRIFT_FEATURES)
        or sum(item["drift_detected"] for item in feature_results) != drift["n_drifted"]
        or metric[0] != drift["drift_share"]
        or str(metric[1]) != version
        or retrain_events != 0
    ):
        raise ValueError("Worker drift metrics or one-shot no-retraining condition failed.")

    html_output = Path("/results/29_worker_path_drift_20261211.html")
    worker_report_output = Path("/results/29_worker_path_drift_20261211_worker_report.json")
    shutil.copyfile(html_path, html_output)
    shutil.copyfile(worker_json_path, worker_report_output)
    report.update(
        phase="verified",
        worker={
            "normal_monitor_job_completed": True,
            "loaded_model": worker_report["model"],
            "reference": worker_report["reference"],
            "comparison": worker_report["comparison"],
            "result": drift,
            "monitoring_metric": {
                "value": metric[0],
                "model_version": metric[1],
                "details": metric[2],
            },
            "retrain_events_created": retrain_events,
            "html_report": html_output.name,
            "json_report": worker_report_output.name,
        },
    )
    _save_report(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        verify()


if __name__ == "__main__":
    main()
