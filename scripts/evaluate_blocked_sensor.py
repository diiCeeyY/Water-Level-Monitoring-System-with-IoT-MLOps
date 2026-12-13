"""Offline development stress test of the saved v1 anomaly bundle."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.features.anomaly import build_anomaly_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import AnomalyBundle
from wlm.models.rules import diagnose_dataframe
from wlm.tank import load_tank_config
from wlm.training.evaluate_anomaly import evaluate_anomalies

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models/serving_cache/wlm-anomaly-iforest"
SEEDS = (781101, 781102, 781103, 781104)
START = "2027-01-01T00:00:00Z"
GRACE = pd.Timedelta(minutes=30)


def evaluate_seed(seed, bundle):
    config = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]
    blocked = config["event_catalogue"]["sensor_blocked"]
    config.update(
        seed=seed,
        start_time=START,
        days=18,
        split={"names": ["warmup", "evaluation", "tail"], "days": [3, 14, 1]},
        event_catalogue={"sensor_blocked": {**blocked, "split_counts": [0, 5, 0]}},
    )
    raw, events = generate_dataset(config, load_tank_config(ROOT / "config/tank.yaml"))
    features = build_anomaly_features(resample_to_grid(raw), raw=raw, profile=bundle.profile)
    times = features["time"]
    if_flags = bundle.detector.predict(features)
    # Reproduce the original hourly benchmark after the rule change.
    diagnoses = diagnose_dataframe(
        features.drop(columns=["dist_std_15m", "dist_std_30m", "frozen_30m"]), if_flags
    )
    hybrid = diagnoses.ne("normal") | if_flags
    start = pd.Timestamp(START) + pd.Timedelta(days=3)
    stop = start + pd.Timedelta(days=14)
    selected = times.ge(start) & times.le(stop + GRACE)
    masks = {"if": pd.Series(if_flags, index=times.index), "hybrid": hybrid}
    event_rows = []
    for event in events.itertuples():
        onset = pd.Timestamp(event.start_time)
        end = pd.Timestamp(event.end_time)
        assert start <= onset < end <= stop
        window = times.between(onset, end + GRACE)
        row = dict(seed=seed, event_id=int(event.event_id), start_utc=str(onset), end_utc=str(end))
        for name, mask in (masks | {"correct": diagnoses.eq("sensor_blocked")}).items():
            hits = times[window & mask]
            row[name + "_delay_min"] = (
                (hits.iloc[0] - onset).total_seconds() / 60 if len(hits) else None
            )
            if name == "hybrid":
                row["first_hybrid_diagnosis"] = diagnoses.loc[hits.index[0]] if len(hits) else None
        event_rows.append(row)
    assert len(event_rows) == 5
    for name, flags in masks.items():
        metrics = evaluate_anomalies(
            times[selected].reset_index(drop=True),
            flags[selected].to_numpy(),
            diagnoses[selected].tolist(),
            events,
        )
        assert metrics["detected_events"] == sum(
            r[name + "_delay_min"] is not None for r in event_rows
        )
    return event_rows


def main():
    bundle = AnomalyBundle.load(BUNDLE)
    rows = [row for seed in SEEDS for row in evaluate_seed(seed, bundle)]
    summary = {}
    for detector in ["if", "hybrid", "correct"]:
        hits = [r[detector + "_delay_min"] for r in rows if r[detector + "_delay_min"] is not None]
        summary[detector] = {
            "detected": len(hits),
            "events": len(rows),
            "within_60_min": sum(d <= 60 for d in hits),
            "median_minutes_among_hits": float(pd.Series(hits).median()) if hits else None,
            "max_minutes_among_hits": max(hits, default=None),
        }
    report = {
        "scope": "Synthetic blocked-sensor development test; cached v1, offline batch",
        "seeds": SEEDS,
        "start": START,
        "warmup_days": 3,
        "evaluation_days_per_seed": 14,
        "tail_days": 1,
        "grid_minutes": 15,
        "event_grace_minutes": 30,
        "threshold": bundle.detector.threshold,
        "model_version": bundle.version,
        "artifact_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in BUNDLE.iterdir()
            if p.is_file()
        },
        "summary": summary,
        "events": rows,
    }
    path = ROOT / "reports/success/blocked_sensor_development.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
