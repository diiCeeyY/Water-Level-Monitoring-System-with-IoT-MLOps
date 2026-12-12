"""Paired development comparison. Only the blockage rule's variability window changes."""

import hashlib
import json
from pathlib import Path
from statistics import median

import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.features.anomaly import build_anomaly_features, compute_raw_window_stats
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import AnomalyBundle
from wlm.models.rules import diagnose_dataframe
from wlm.tank import load_tank_config

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models/serving_cache/wlm-anomaly-iforest"
SEEDS = range(781201, 781207)
START = pd.Timestamp("2027-03-01", tz="UTC")
EVAL_START = START + pd.Timedelta(days=3)
STOP = EVAL_START + pd.Timedelta(days=14)


def alternate_diagnosis(features, flags, baseline, distance_std):
    # Leave the two higher-priority sensor rules and all IF inputs untouched.
    eligible = ~baseline.isin(["sensor_invalid", "sensor_frozen"])
    blocked = distance_std.lt(0.10) & features.level.ge(90) & features.pump_frac_1h.lt(0.05)
    result = baseline.copy()
    result.loc[eligible & blocked] = "sensor_blocked"
    fallback = baseline.eq("sensor_blocked") & ~blocked
    if fallback.any():
        # At equality the blocked predicate is false. Rows previously diagnosed
        # blocked already failed the higher-priority invalid and frozen predicates.
        rest = features.loc[fallback].assign(dist_std_1h=0.10)
        result.loc[fallback] = diagnose_dataframe(rest, flags[fallback])
    return result


def delays(times, mask, window, onset):
    hits = times[mask & window]
    return (hits.iloc[0] - onset).total_seconds() / 60 if len(hits) else None


def episodes(mask):
    return int((mask & ~mask.shift(fill_value=False)).sum())


def evaluate(seed, control, bundle):
    config = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]
    count = 0 if control else 5
    spec = config["event_catalogue"]["sensor_blocked"]
    config.update(
        seed=seed,
        start_time=START.isoformat(),
        days=18,
        split={"names": ["warmup", "evaluation", "tail"], "days": [3, 14, 1]},
        event_catalogue={"sensor_blocked": dict(spec, split_counts=[0, count, 0])},
    )
    raw, events = generate_dataset(config, load_tank_config(ROOT / "config/tank.yaml"))
    assert len(events) == count
    frame = build_anomaly_features(resample_to_grid(raw), raw=raw, profile=bundle.profile)
    times = frame.time
    flags = bundle.detector.predict(frame)
    base = diagnose_dataframe(frame, flags)
    short = compute_raw_window_stats(raw, times, window=pd.Timedelta(minutes=30))
    assert times.equals(short.time)
    assert alternate_diagnosis(frame, flags, base, frame.dist_std_1h).equals(base)
    diagnoses = {"60min": base, "30min": alternate_diagnosis(frame, flags, base, short.dist_std_1h)}
    records = []
    for event in events.itertuples():
        onset, end = pd.Timestamp(event.start_time), pd.Timestamp(event.end_time)
        assert EVAL_START <= onset < end <= STOP
        window = times.between(onset, end + pd.Timedelta(minutes=30))
        row = {"seed": seed, "id": event.event_id, "start_utc": str(onset), "end_utc": str(end)}
        for name, diag in diagnoses.items():
            row[name] = {
                "correct_min": delays(times, diag.eq("sensor_blocked"), window, onset),
                "any_flag_min": delays(times, diag.ne("normal") | flags, window, onset),
            }
        records.append(row)
    if not control:
        return records
    score = times.ge(EVAL_START) & times.lt(STOP)
    assert score.sum() == 14 * 96
    full_idle = frame.level.ge(90) & frame.pump_frac_1h.eq(0)
    result = {"seed": seed, "weeks": 2, "full_idle_bins": int((score & full_idle).sum())}
    for name, diag in diagnoses.items():
        block = diag.eq("sensor_blocked")
        result[name] = {
            "blocked_bins": int(block[score].sum()),
            "blocked_full_idle_bins": int((block & full_idle & score).sum()),
            "blocked_episodes": episodes(block[score]),
            "any_anomaly_episodes": episodes((diag.ne("normal") | flags)[score]),
            "actionable_flagged_bins": int((score & ~diag.isin(["normal", "sensor_spike"])).sum()),
        }
    return result


def main():
    bundle = AnomalyBundle.load(BUNDLE)
    events = [row for seed in SEEDS for row in evaluate(seed, False, bundle)]
    controls = [evaluate(seed + 100, True, bundle) for seed in SEEDS]
    summary = {}
    for name in ["60min", "30min"]:
        summary[name] = {}
        for metric in ["correct_min", "any_flag_min"]:
            hits = [row[name][metric] for row in events if row[name][metric] is not None]
            summary[name][metric] = {
                "detected": len(hits),
                "within_hour": sum(d <= 60 for d in hits),
                "median": median(hits) if hits else None,
                "max": max(hits, default=None),
            }
        summary[name]["control_totals"] = {
            k: sum(row[name][k] for row in controls) for k in controls[0][name]
        }
    report = {
        "protocol": "Fresh offline synthetic stress and event-free control scenarios; same "
        "15-minute right-edge features, cached v1 IF and threshold, priority and rules. "
        "Only the blocked predicate uses trailing 30 vs 60 minutes of valid raw distances. "
        "Default raw interval 1 minute. Three warmup days, fourteen evaluation days, one "
        "tail day; event matching through end plus 30 minutes. Control episodes count runs "
        "of consecutive flagged grid points within each seed; no cross-seed merging.",
        "version": bundle.version,
        "threshold": bundle.detector.threshold,
        "bundle_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in BUNDLE.iterdir()
            if p.is_file()
        },
        "events_count": len(events),
        "control_weeks": sum(r["weeks"] for r in controls),
        "healthy_full_idle_hours": sum(r["full_idle_bins"] for r in controls) / 4,
        "summary": summary,
        "events": events,
        "controls": controls,
    }
    dest = ROOT / "reports/success/blocked_sensor_window_comparison.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("healthy_full_idle_hours", "summary")}, indent=2))


if __name__ == "__main__":
    main()
