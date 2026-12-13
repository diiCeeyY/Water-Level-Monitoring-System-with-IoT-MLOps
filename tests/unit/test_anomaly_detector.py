"""Unit tests for IsolationForest model and evaluation (src/wlm/models/anomaly.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wlm.models.anomaly import AnomalyDetector, apply_persistence_filter
from wlm.training.evaluate_anomaly import evaluate_anomalies


def test_persistence_filter_suppresses_isolated_single_step():
    flags = np.array([False, True, False, False, True, True, False])
    # window=3, min_hits=2
    filtered = apply_persistence_filter(flags, window=3, min_hits=2)
    # The isolated True at index 1 is suppressed
    assert not filtered[1]
    # The cluster at indices 4 and 5 is kept
    assert filtered[5]


def test_anomaly_detector_fit_and_calibrate():
    n = 200
    features = pd.DataFrame(
        {
            "f1": np.random.normal(0, 1, n),
            "f2": np.random.normal(10, 2, n),
        }
    )

    detector = AnomalyDetector.create(["f1", "f2"], n_estimators=50)
    detector.fit(features)

    scores = detector.score(features)
    assert len(scores) == n
    assert np.isfinite(scores).all()

    thr = detector.calibrate_threshold(features, max_fp_per_week=2.0)
    assert thr > np.median(scores)

    preds = detector.predict(features)
    assert len(preds) == n
    assert isinstance(preds[0], (bool, np.bool_))


def test_evaluate_anomalies_event_recall():
    times = pd.date_range("2026-07-01T00:00:00Z", periods=100, freq="15min")
    detections = np.zeros(100, dtype=bool)
    # Simulate detection at steps 20-22
    detections[20:23] = True
    diagnoses = ["normal"] * 100
    diagnoses[20] = "leak_suspected"

    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "device_id": "tank-01",
                "start_time": times[18],
                "end_time": times[25],
                "event_type": "leak",
            }
        ]
    )

    report = evaluate_anomalies(times, detections, diagnoses, events)
    assert report["overall_event_recall"] == 1.0
    assert report["detected_events"] == 1
    assert report["false_alarms_total"] == 0
    assert report["diagnosis_accuracy"] == 1.0


def test_false_alarm_rate_counts_actionable_episodes_not_flagged_bins():
    times = pd.date_range("2026-07-01T00:00:00Z", periods=20, freq="15min")
    detections = np.zeros(20, dtype=bool)
    detections[1:4] = True
    detections[8:10] = True
    detections[12:16] = True
    diagnoses = ["normal"] * 20
    diagnoses[1:4] = ["leak_suspected"] * 3
    diagnoses[8:10] = ["unexpected_consumption"] * 2
    diagnoses[12:16] = ["sensor_spike"] * 4
    events = pd.DataFrame(columns=["start_time", "end_time", "event_type"])

    report = evaluate_anomalies(times, detections, diagnoses, events)

    assert report["false_alarms_total"] == 2
    assert report["false_episodes_by_diagnosis"] == {
        "leak_suspected": 1,
        "unexpected_consumption": 1,
    }
