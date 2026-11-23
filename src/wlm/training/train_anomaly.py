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
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wlm.features.anomaly import ANOMALY_FEATURE_COLS, build_anomaly_features
from wlm.features.forecasting import fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.anomaly import AnomalyDetector
from wlm.models.rules import diagnose_dataframe
from wlm.training.evaluate_anomaly import evaluate_anomalies
from wlm.training.split import load_split_boundaries

logger = logging.getLogger(__name__)


def train_and_evaluate_anomaly(
    raw_path: str | Path = "data/raw/historical_90d.parquet",
    events_path: str | Path = "data/raw/events_90d.parquet",
    params_path: str | Path = "params.yaml",
) -> dict[str, Any]:
    """Train Isolation Forest and evaluate the hybrid detector."""
    logger.info("Loading raw telemetry from %s and events from %s...", raw_path, events_path)
    raw = pd.read_parquet(raw_path)
    events = pd.read_parquet(events_path)

    # 15-minute grid
    grid = resample_to_grid(raw)
    boundaries = load_split_boundaries(params_path)

    # Consumption profile on training only
    logger.info("Fitting consumption profile on training data up to %s...", boundaries.val_start)
    profile = fit_consumption_profile(grid, train_end=boundaries.val_start)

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
        s = pd.Timestamp(ev["start_time"], tz="UTC")
        e = pd.Timestamp(ev["end_time"], tz="UTC")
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
        "validation": val_report,
        "test": test_report,
    }

    # Save report
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "anomaly_evaluation.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved anomaly evaluation report to %s", out_file)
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
    args = parser.parse_args()

    results = train_and_evaluate_anomaly(args.data, args.events, args.params)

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
