"""Event-level and point-level anomaly evaluation (PROJECT_GUIDE.md §14.5).

Evaluates anomaly detectors and diagnosis rules against ground truth events:
  - Event recall per type: detection inside [start, end + 30 min]
  - Detection delay: first detection time minus event start time
  - False alarms: detections occurring outside all known event windows, normalized per week
  - Diagnosis accuracy: fraction of detected events assigned the matching diagnosis
"""

from __future__ import annotations

import json
from typing import TypedDict

import numpy as np
import pandas as pd

from wlm.models.rules import (
    DIAGNOSIS_LEAK,
    DIAGNOSIS_NORMAL,
    DIAGNOSIS_PUMP_NO_FLOW,
    DIAGNOSIS_SENSOR_BLOCKED,
    DIAGNOSIS_SENSOR_FROZEN,
    DIAGNOSIS_SENSOR_INVALID,
    DIAGNOSIS_SENSOR_SPIKE,
    DIAGNOSIS_SURGE,
)

EVENT_TYPE_TO_DIAGNOSIS = {
    "leak": DIAGNOSIS_LEAK,
    "sensor_frozen": DIAGNOSIS_SENSOR_FROZEN,
    "sensor_blocked": DIAGNOSIS_SENSOR_BLOCKED,
    "sensor_spike": DIAGNOSIS_SENSOR_SPIKE,
    "sensor_dropout": DIAGNOSIS_SENSOR_INVALID,
    "supply_outage": DIAGNOSIS_PUMP_NO_FLOW,
    "consumption_surge": DIAGNOSIS_SURGE,
}


class AnomalyEvaluationReport(TypedDict):
    first_detection_minutes: dict[str, list[float | None]]
    event_recall_by_type: dict[str, float]
    overall_event_recall: float
    mean_delay_minutes_by_type: dict[str, float]
    diagnosis_delays_minutes: dict[str, list[float | None]]
    false_episodes_by_diagnosis: dict[str, int]
    false_alarms_total: int
    false_alarms_per_week: float
    diagnosis_accuracy: float
    point_precision: float
    point_recall: float
    point_f1: float
    total_events: int
    detected_events: int


def evaluate_anomalies(
    timestamps: pd.Series | pd.DatetimeIndex,
    detections: np.ndarray | pd.Series,
    diagnoses: pd.Series | list[str] | None,
    events_df: pd.DataFrame,
    *,
    grace_period: pd.Timedelta = pd.Timedelta(minutes=30),
) -> AnomalyEvaluationReport:
    """Evaluate detector performance against ground-truth events.

    Parameters
    ----------
    timestamps:   Sequence of grid timestamps (UTC).
    detections:   Boolean array of anomaly detections (aligned with timestamps).
    diagnoses:    Diagnosis strings (aligned with timestamps) or None.
    events_df:    DataFrame of ground truth events (columns: start_time, end_time, event_type).
    grace_period: Allowed buffer after event end for timely detection (default 30 min).
    """
    ts = pd.to_datetime(timestamps, utc=True)
    det = np.asarray(detections, dtype=bool)
    diag = list(diagnoses) if diagnoses is not None else [DIAGNOSIS_NORMAL] * len(ts)

    df = pd.DataFrame({"time": ts, "detected": det, "diagnosis": diag})

    # Filter events that overlap with the timestamp range
    t_min = ts.min()
    t_max = ts.max()
    ev_start = pd.to_datetime(events_df["start_time"], utc=True)
    ev_end = pd.to_datetime(events_df["end_time"], utc=True)

    relevant_events = events_df.loc[ev_end.gt(t_min) & ev_start.le(t_max)].copy()

    # Build mask of all event intervals (including grace period) to count false alarms
    in_event_mask = np.zeros(len(df), dtype=bool)
    event_recalls: dict[str, list[bool]] = {}
    event_delays: dict[str, list[float]] = {}
    delays: dict[str, list[float | None]] = {}
    first_delays: dict[str, list[float | None]] = {}
    correct_diagnoses = 0
    total_detected = 0

    for _, event in relevant_events.iterrows():
        etype = str(event["event_type"])
        e_start = pd.to_datetime(event["start_time"], utc=True)
        e_end = pd.to_datetime(event["end_time"], utc=True)
        window_end = e_end + grace_period

        # Mark mask
        mask = (ts >= e_start) & (ts <= window_end)
        in_event_mask |= mask

        # Check detections inside event window
        event_dets = df.loc[mask & df["detected"]]
        detected = len(event_dets) > 0

        event_recalls.setdefault(etype, []).append(detected)

        expected = EVENT_TYPE_TO_DIAGNOSIS.get(etype)
        matching = event_dets.loc[event_dets.diagnosis.eq(expected), "time"]
        label = etype
        if etype == "leak":
            params = event.get("params", {})
            if isinstance(params, str):
                params = json.loads(params)
            if isinstance(params, dict):
                label = params.get("subtype", etype)
        delay = None if matching.empty else (matching.min() - e_start).total_seconds() / 60
        delays.setdefault(label, []).append(delay)
        first_delays.setdefault(label, []).append(
            (event_dets.time.min() - e_start).total_seconds() / 60 if detected else None
        )
        if detected:
            total_detected += 1
            first_t = event_dets["time"].min()
            delay_min = max(0.0, (first_t - e_start).total_seconds() / 60.0)
            event_delays.setdefault(etype, []).append(delay_min)

            # Check diagnosis agreement
            expected_diag = EVENT_TYPE_TO_DIAGNOSIS.get(etype)
            if expected_diag is not None:
                # Did any detection in this event have the expected diagnosis?
                matching_diags = event_dets["diagnosis"].eq(expected_diag)
                if matching_diags.any():
                    correct_diagnoses += 1

    # False alarms: count actionable alarm episodes, not each 15-minute flagged bin.
    fa_mask = df["detected"] & (~in_event_mask)
    actionable = fa_mask & ~df["diagnosis"].isin([DIAGNOSIS_SENSOR_SPIKE, DIAGNOSIS_NORMAL])
    if diagnoses is None:
        actionable = fa_mask
    starts = actionable & (
        ~actionable.shift(fill_value=False) | df.time.diff().gt(pd.Timedelta(minutes=15))
    )
    diagnosis_starts = starts | (actionable & df.diagnosis.ne(df.diagnosis.shift()))
    episodes = df.loc[diagnosis_starts, "diagnosis"].value_counts().to_dict()
    total_fa = int(diagnosis_starts.sum())

    total_span_days = max(1.0, (t_max - t_min).total_seconds() / 86400.0)
    fa_per_week = float(total_fa / (total_span_days / 7.0))

    # Event recall by type
    recall_by_type = {etype: float(np.mean(recalls)) for etype, recalls in event_recalls.items()}
    overall_recall = (
        float(np.mean([hit for recs in event_recalls.values() for hit in recs]))
        if event_recalls
        else 1.0
    )

    mean_delay_by_type = {
        etype: float(np.mean(delays)) if delays else 0.0 for etype, delays in event_delays.items()
    }
    diag_acc = float(correct_diagnoses / total_detected) if total_detected > 0 else 0.0

    # Point-level stats
    # Point ground truth is in_event_mask
    tp = int((df["detected"] & in_event_mask).sum())
    fp = int(fa_mask.sum())
    fn = int(((~df["detected"]) & in_event_mask).sum())

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return AnomalyEvaluationReport(
        first_detection_minutes=first_delays,
        event_recall_by_type=recall_by_type,
        overall_event_recall=overall_recall,
        mean_delay_minutes_by_type=mean_delay_by_type,
        diagnosis_delays_minutes=delays,
        false_episodes_by_diagnosis=episodes,
        false_alarms_total=total_fa,
        false_alarms_per_week=fa_per_week,
        diagnosis_accuracy=diag_acc,
        point_precision=prec,
        point_recall=rec,
        point_f1=f1,
        total_events=len(relevant_events),
        detected_events=total_detected,
    )
