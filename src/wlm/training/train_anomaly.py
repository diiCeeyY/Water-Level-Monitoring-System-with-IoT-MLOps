"""Training and evaluation pipeline for anomaly detection (PROJECT_GUIDE.md §14).

Trains IsolationForest on unlabeled historical data, calibrates decision
threshold on the validation split (limiting normal false alarms to <= 1/week),
applies deterministic diagnosis rules, and evaluates event recall and delay
against ground-truth labels on the test split.

CLI
---
python -m wlm.training.train_anomaly --params params.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wlm.features.anomaly import ANOMALY_FEATURE_COLS, build_anomaly_features
from wlm.features.forecasting import fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.anomaly import AnomalyDetector
from wlm.models.bundle import AnomalyBundle, compute_feature_set_hash
from wlm.models.rules import diagnose_dataframe
from wlm.training.evaluate_anomaly import evaluate_anomalies
from wlm.training.sealed import ensure_not_sealed_training_data
from wlm.training.split import load_split_boundaries

logger = logging.getLogger(__name__)


def _train_anomaly(
    raw_path: str | Path = "data/raw/historical_90d.parquet",
    events_path: str | Path = "data/raw/events_90d.parquet",
    params_path: str | Path = "params.yaml",
    *,
    report_dir: Path = Path("reports"),
) -> tuple[dict[str, Any], AnomalyDetector, pd.DataFrame]:
    """Train Isolation Forest and return the evaluation report and fitted state."""
    ensure_not_sealed_training_data(raw_path)
    ensure_not_sealed_training_data(events_path)
    logger.info("Loading raw telemetry from %s and events from %s...", raw_path, events_path)
    raw = pd.read_parquet(raw_path)
    events = pd.read_parquet(events_path)

    # 15-minute grid
    grid = resample_to_grid(raw)
    boundaries = load_split_boundaries(params_path)

    # Consumption profile on training only
    logger.info("Fitting consumption profile on training data up to %s...", boundaries.val_start)
    profile = fit_consumption_profile(
        grid, train_end=boundaries.val_start - pd.Timedelta(minutes=15)
    )

    # Anomaly features
    logger.info("Building anomaly features...")
    features = build_anomaly_features(grid, raw=raw, profile=profile)

    # Split
    t = features["time"]
    train_feat = features.loc[t.ge(boundaries.train_start) & t.lt(boundaries.val_start)].copy()
    val_feat = features.loc[t.ge(boundaries.val_start) & t.lt(boundaries.test_start)].copy()
    test_feat = features.loc[t.ge(boundaries.test_start) & t.lt(boundaries.end)].copy()

    logger.info(
        "Split sizes — Train: %d, Val: %d, Test: %d",
        len(train_feat),
        len(val_feat),
        len(test_feat),
    )

    # Train IsolationForest (unlabeled train split)
    detector = AnomalyDetector.create(list(ANOMALY_FEATURE_COLS))
    logger.info("Fitting Isolation Forest on unlabeled training data...")
    detector.fit(train_feat)

    # Threshold calibration on validation period
    logger.info("Calibrating threshold on validation period...")
    # Find normal intervals in val (times not in any val event)
    val_t_min = val_feat["time"].min()
    val_t_max = val_feat["time"].max()
    val_events = events.loc[
        pd.to_datetime(events["end_time"], utc=True).ge(val_t_min)
        & pd.to_datetime(events["start_time"], utc=True).le(val_t_max)
    ]

    val_normal_mask = np.ones(len(val_feat), dtype=bool)
    for _, ev in val_events.iterrows():
        s = pd.to_datetime(ev["start_time"], utc=True)
        e = pd.to_datetime(ev["end_time"], utc=True)
        val_normal_mask &= ~(val_feat["time"].ge(s) & val_feat["time"].le(e))

    calibrated_thr = detector.calibrate_threshold(val_feat, val_normal_mask, max_fp_per_week=1.0)
    logger.info("Calibrated threshold: %.4f", calibrated_thr)

    # Predictions & Diagnosis
    val_anom_if = detector.predict(val_feat)
    val_diags = diagnose_dataframe(val_feat, val_anom_if)
    # Anomaly flag is true if statistical anomaly OR any hardware sensor rule fired
    val_combined_flag = val_anom_if | (~val_diags.eq("normal"))
    val_report = evaluate_anomalies(val_feat["time"], val_combined_flag, val_diags, events)

    test_anom_if = detector.predict(test_feat)
    test_diags = diagnose_dataframe(test_feat, test_anom_if)
    test_combined_flag = test_anom_if | (~test_diags.eq("normal"))
    test_report = evaluate_anomalies(test_feat["time"], test_combined_flag, test_diags, events)

    results = {
        "threshold": calibrated_thr,
        "feature_cols": list(ANOMALY_FEATURE_COLS),
        "validation_if_only": evaluate_anomalies(val_feat.time, val_anom_if, None, events),
        "test_if_only": evaluate_anomalies(test_feat.time, test_anom_if, None, events),
        "validation": val_report,
        "test": test_report,
    }

    # Save report
    out_dir = report_dir
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "anomaly_evaluation.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved anomaly evaluation report to %s", out_file)
    return results, detector, profile


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _data_sha256(*paths: str | Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:16]


def train_and_evaluate_anomaly(
    raw_path: str | Path = "data/raw/historical_90d.parquet",
    events_path: str | Path = "data/raw/events_90d.parquet",
    params_path: str | Path = "params.yaml",
    *,
    mlflow_uri: str | None = None,
    no_mlflow: bool = False,
    save_bundle: bool = False,
    register: bool = False,
) -> dict[str, Any]:
    """Train, evaluate, optionally track, save, and register the anomaly detector."""
    if register and no_mlflow:
        raise ValueError("--register cannot be used with --no-mlflow")
    ensure_not_sealed_training_data(raw_path)
    ensure_not_sealed_training_data(events_path)

    mlflow = None
    tracking_uri = mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    if not no_mlflow:
        try:
            import mlflow as mlflow_client

            mlflow_client.set_tracking_uri(tracking_uri)
            mlflow_client.set_experiment("wlm-anomaly")
            mlflow = mlflow_client
        except Exception as exc:
            if register:
                raise RuntimeError(f"Cannot connect to MLflow for registration: {exc}") from exc
            logger.warning("MLflow unavailable; continuing without run tracking: %s", exc)

    run_context = None
    if mlflow is not None:
        try:
            run_context = mlflow.start_run(run_name="anomaly-manual")
        except Exception as exc:
            if register:
                raise RuntimeError(f"Cannot start MLflow run for registration: {exc}") from exc
            logger.warning("Could not start MLflow run; training without tracking: %s", exc)

    if run_context is None:
        results, detector, profile = _train_anomaly(raw_path, events_path, params_path)
        run_id = None
    else:
        with run_context as run:
            results, detector, profile = _train_anomaly(raw_path, events_path, params_path)
            test_report = results["test"]
            val_report = results["validation"]
            sensor_recalls = [
                recall
                for event_type, recall in test_report["event_recall_by_type"].items()
                if event_type.startswith("sensor_")
            ]
            val_sensor_recalls = [
                recall
                for event_type, recall in val_report["event_recall_by_type"].items()
                if event_type.startswith("sensor_")
            ]
            feature_hash = compute_feature_set_hash(list(ANOMALY_FEATURE_COLS))
            mlflow.set_tags(
                {
                    "git_commit": _git_commit(),
                    "data_sha256": _data_sha256(raw_path, events_path),
                    "trigger": "manual",
                    "feature_set_hash": feature_hash,
                }
            )
            mlflow.log_params(
                {
                    "model": "IsolationForest",
                    "n_features": len(ANOMALY_FEATURE_COLS),
                    "threshold": float(detector.threshold),
                }
            )
            mlflow.log_metrics(
                {
                    "val_overall_event_recall": val_report["overall_event_recall"],
                    "val_leak_recall": val_report["event_recall_by_type"].get("leak", 0.0),
                    "val_sensor_recall": min(val_sensor_recalls, default=0.0),
                    "val_false_alarms_per_week": val_report["false_alarms_per_week"],
                    "test_overall_event_recall": test_report["overall_event_recall"],
                    "test_leak_recall": test_report["event_recall_by_type"].get("leak", 0.0),
                    "test_sensor_recall": min(sensor_recalls, default=0.0),
                    "test_false_alarms_per_week": test_report["false_alarms_per_week"],
                }
            )
            mlflow.log_artifact(str(Path("reports") / "anomaly_evaluation.json"))
            mlflow.log_artifact(str(params_path))

            if save_bundle or register:
                bundle_dir = Path("models") / "wlm-anomaly-iforest"
                bundle = AnomalyBundle(
                    detector=detector,
                    model_name="wlm-anomaly-iforest",
                    version="1",
                    metadata={
                        "feature_set_hash": feature_hash,
                        "test_leak_recall": test_report["event_recall_by_type"].get("leak", 0.0),
                        "test_sensor_recall": min(sensor_recalls, default=0.0),
                        "test_false_alarms_per_week": test_report["false_alarms_per_week"],
                    },
                    profile=profile,
                )
                bundle.save(bundle_dir)
                if register:
                    from mlflow import MlflowClient
                    from mlflow.exceptions import MlflowException

                    client = MlflowClient(tracking_uri=tracking_uri)
                    client.log_artifacts(
                        run.info.run_id, str(bundle_dir), artifact_path="model_bundle"
                    )
                    model_name = "wlm-anomaly-iforest"
                    try:
                        client.create_registered_model(model_name)
                    except MlflowException:
                        client.get_registered_model(model_name)
                    version = client.create_model_version(
                        name=model_name,
                        source=f"runs:/{run.info.run_id}/model_bundle",
                        run_id=run.info.run_id,
                    )
                    client.set_registered_model_alias(model_name, "challenger", version.version)
                    logger.info(
                        "Registered %s v%s with alias 'challenger'",
                        model_name,
                        version.version,
                    )
        run_id = run.info.run_id

    if run_context is None and (save_bundle or register):
        AnomalyBundle(
            detector=detector,
            model_name="wlm-anomaly-iforest",
            profile=profile,
        ).save(Path("models") / "wlm-anomaly-iforest")

    if run_id is not None:
        logger.info("Anomaly MLflow run: %s", run_id)
    elif not no_mlflow:
        logger.warning("Anomaly evaluation completed without an MLflow run.")
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train and evaluate anomaly detection")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--data", default="data/raw/historical_90d.parquet", help="Path to raw parquet"
    )
    parser.add_argument(
        "--events", default="data/raw/events_90d.parquet", help="Path to events parquet"
    )
    parser.add_argument("--mlflow-uri", default=None, help="MLflow tracking URI")
    parser.add_argument("--save-bundle", action="store_true", help="Save bundle under models/")
    parser.add_argument("--register", action="store_true", help="Register challenger in MLflow")
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Disable tracking for reproducible DVC runs"
    )
    args = parser.parse_args()

    results = train_and_evaluate_anomaly(
        args.data,
        args.events,
        args.params,
        mlflow_uri=args.mlflow_uri,
        no_mlflow=args.no_mlflow,
        save_bundle=args.save_bundle,
        register=args.register,
    )

    test_rep = results["test"]
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION TEST REPORT (Event-Level)")
    print("=" * 60)
    print(f"Overall Event Recall:      {test_rep['overall_event_recall'] * 100:.1f}%")
    print(f"Total Detected Events:     {test_rep['detected_events']} / {test_rep['total_events']}")
    print(f"False Alarms per Week:     {test_rep['false_alarms_per_week']:.2f} / week")
    print(f"Diagnosis Accuracy:        {test_rep['diagnosis_accuracy'] * 100:.1f}%")
    print("\nRecall by Event Type:")
    for etype, rec in test_rep["event_recall_by_type"].items():
        delay = test_rep["mean_delay_minutes_by_type"].get(etype, 0.0)
        print(f"  - {etype:<22} Recall: {rec * 100:5.1f}% | Avg Delay: {delay:4.1f} min")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
