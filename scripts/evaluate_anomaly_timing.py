"""Paired offline anomaly timing check. No registry or live-service operations."""

import argparse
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
from wlm.training.evaluate_anomaly import EVENT_TYPE_TO_DIAGNOSIS

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"sensor_frozen": 5, "leak_burst": 3, "leak_slow": 3, "sensor_blocked": 4}
LIMITS = {"slow": 360, "burst": 60, "sensor_blocked": 60, "sensor_frozen": 60}


def signals(raw, times):
    # Use only completed minutes, so higher-rate sensors do not change the lag.
    data = raw.set_index(pd.to_datetime(raw.ts, utc=True)).sort_index()
    readings = data.volume_l.where(data.sensor_ok)
    minute = readings.resample("1min", closed="right", label="right").median()
    idle = data.pump_on.resample("1min", closed="right", label="right").max().eq(0)
    smooth = minute.rolling(3, min_periods=2).median()
    # Continuous loss should persist across multiple overlapping intervals.
    loss10 = smooth.shift(10) - smooth
    burst = loss10.rolling(28, min_periods=25).quantile(0.1).ge(7) & idle.rolling(40).sum().ge(37)
    # Assess the lower tail of volume losses over five hours to reduce the
    # influence of discrete household draws. Ignore intervals crossing refills.
    loss30 = (smooth.shift(30) - smooth).where(idle.rolling(33).sum().ge(31))
    slow = loss30.rolling(270, min_periods=220).quantile(0.1).ge(1.0)
    return (
        burst.reindex(times, fill_value=False).to_numpy(),
        slow.reindex(times, fill_value=False).to_numpy(),
    )


def evaluate(seed, control, bundle, start):
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]
    counts = {} if control else COUNTS
    cfg.update(
        seed=seed,
        start_time=start.isoformat(),
        days=32,
        split={"names": ["warmup", "evaluation", "tail"], "days": [3, 28, 1]},
        event_catalogue={
            k: dict(cfg["event_catalogue"][k], split_counts=[0, n, 0]) for k, n in counts.items()
        },
    )
    raw, events = generate_dataset(cfg, load_tank_config(ROOT / "config/tank.yaml"))
    f = build_anomaly_features(resample_to_grid(raw), raw=raw, profile=bundle.profile)
    flags = bundle.detector.predict(f)
    base = diagnose_dataframe(f.drop(columns=["frozen_30m"], errors="ignore"), flags)
    frozen = diagnose_dataframe(f, flags)
    burst, slow = signals(raw, f.time)
    eligible = frozen.isin(["normal", "unexpected_consumption"])
    variants = {
        "baseline": base,
        "frozen_only": frozen,
        "burst_only": frozen.mask(burst & eligible, "leak_suspected"),
        "candidate": frozen.mask((burst | slow) & eligible, "leak_suspected"),
    }
    score = f.time.ge(start + pd.Timedelta(days=3)) & f.time.lt(start + pd.Timedelta(days=31))
    assert score.sum() == 28 * 96 and len(events) == sum(counts.values())
    rows = []
    for name, diag in variants.items():
        confirmed = diag.eq("leak_suspected").rolling(3, min_periods=2).sum().ge(2)
        if control:
            flags_by_type = {
                "confirmed_leak": confirmed,
                "leak": diag.eq("leak_suspected"),
                "frozen": diag.eq("sensor_frozen"),
                "actionable": ~diag.isin(["normal", "sensor_spike"]),
            }
            results = {}
            for label, mask in flags_by_type.items():
                values = mask[score]
                results[label] = int((values & ~values.shift(fill_value=False)).sum())
            rows.append(dict(seed=seed, rule=name, weeks=4, **results))
        for ev in events.itertuples():
            onset = pd.Timestamp(ev.start_time)
            key = json.loads(ev.params)["subtype"]
            expected = EVENT_TYPE_TO_DIAGNOSIS[ev.event_type]
            window = f.time.between(onset, pd.Timestamp(ev.end_time) + pd.Timedelta(minutes=30))

            def delay(mask):
                hits = f.time[window & mask]
                return int((hits.iloc[0] - onset).total_seconds() / 60) if len(hits) else None

            rows.append(
                dict(
                    rule=name,
                    seed=seed,
                    event=ev.event_id,
                    type=key,
                    start=ev.start_time,
                    any_min=delay(flags | diag.ne("normal")),
                    correct_min=delay(diag.eq(expected)),
                    confirmation_min=delay(confirmed) if ev.event_type == "leak" else None,
                )
            )
    return rows


def run(fresh):
    bundle = AnomalyBundle.load(ROOT / "models/serving_cache/wlm-anomaly-iforest")
    start = pd.Timestamp("2027-10-01" if fresh else "2027-08-01", tz="UTC")
    first = 784001 if fresh else 783001
    events = [x for seed in range(first, first + 6) for x in evaluate(seed, False, bundle, start)]
    controls = [
        x for seed in range(first + 100, first + 104) for x in evaluate(seed, True, bundle, start)
    ]
    summary = {}
    for variant in ["baseline", "frozen_only", "burst_only", "candidate"]:
        group = [x for x in events if x["rule"] == variant]
        metrics = {}
        for key, limit in LIMITS.items():
            subset = [x for x in group if x["type"] == key]
            metrics[key] = {
                "total": len(subset),
                "diagnosed": sum(x["correct_min"] is not None for x in subset),
            }
            for col in ["any_min", "correct_min", "confirmation_min"]:
                if col == "confirmation_min" and key.startswith("sensor"):
                    continue
                metrics[key][col + "_on_time"] = sum(
                    x[col] is not None and x[col] <= limit for x in subset
                )
        metrics["control_episodes"] = {
            k: sum(x[k] for x in controls if x["rule"] == variant)
            for k in ["confirmed_leak", "leak", "frozen", "actionable"]
        }
        summary[variant] = metrics
        print(variant, metrics, flush=True)
    label = "fresh" if fresh else "selection"
    result = dict(
        stage=label,
        window_start=str(start),
        warmup_days=3,
        days_per_seed=28,
        control_weeks=16,
        matching_grace_min=30,
        threshold=bundle.detector.threshold,
        limits_min=LIMITS,
        summary=summary,
        events=events,
        controls=controls,
    )
    path = ROOT / "reports/success" / f"anomaly_timing_{label}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    run(parser.parse_args().fresh)
