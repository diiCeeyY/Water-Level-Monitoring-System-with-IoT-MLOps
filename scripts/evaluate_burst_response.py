"""Compare a sustained pump-off drawdown rule with frozen v1 anomaly diagnosis."""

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
MIXED = {"sensor_frozen": 5, "leak_burst": 3, "leak_slow": 3, "sensor_blocked": 4}


def drawdown(raw, times):
    data = raw.set_index(pd.to_datetime(raw.ts, utc=True)).sort_index()
    groups = data.resample("5min", closed="right", label="right")
    volume = groups.volume_l.median().where(groups.volume_l.count() >= 3)
    idle = groups.pump_on.max().eq(0).rolling(6).sum().eq(6)
    consistent = (-volume.diff()).ge(2).rolling(5).sum().ge(4)
    fast = (volume.shift(5) - volume).ge(20)
    ok = volume.rolling(6).count().eq(6)
    return (idle & consistent & fast & ok).reindex(times, fill_value=False).to_numpy()


def sustained_loss(raw, times):
    """Require persistent loss across overlapping ten-minute intervals."""
    data = raw.set_index(pd.to_datetime(raw.ts, utc=True)).sort_index().asfreq("1min")
    volume = data.volume_l.where(data.sensor_ok.eq(True))
    drops = volume.shift(10) - volume
    # 35 pairs span 45 minutes. Require at least 31 valid pairs.
    valid = drops.rolling(35, min_periods=1).count().ge(31)
    consistent = drops.rolling(35, min_periods=31).quantile(0.10).ge(6)
    idle = data.pump_on.eq(True).astype(int).rolling(45).max().eq(0)
    return (valid & consistent & idle).reindex(times, fill_value=False).to_numpy()


def evaluate(seed, group, bundle, rule):
    config = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]
    start = pd.Timestamp("2027-05-01" if group == "original" else "2027-08-01", tz="UTC")
    counts = {} if group == "healthy" else MIXED
    config.update(
        seed=seed,
        start_time=start.isoformat(),
        days=32,
        split={"names": ["warmup", "evaluation", "tail"], "days": [3, 28, 1]},
        event_catalogue={
            k: dict(config["event_catalogue"][k], split_counts=[0, n, 0]) for k, n in counts.items()
        },
    )
    raw, events = generate_dataset(config, load_tank_config(ROOT / "config/tank.yaml"))
    f = build_anomaly_features(resample_to_grid(raw), raw=raw, profile=bundle.profile)
    flags = bundle.detector.predict(f)
    base = diagnose_dataframe(f.drop(columns="frozen_30m"), flags)
    candidate = base.mask(
        rule(raw, f.time) & base.isin(["normal", "unexpected_consumption"]), "leak_suspected"
    )
    score = f.time.ge(start + pd.Timedelta(days=3)) & f.time.lt(start + pd.Timedelta(days=31))
    records = []
    for label, diag in [("baseline", base), ("candidate", candidate)]:
        for event in events.itertuples():
            onset = pd.Timestamp(event.start_time)
            window = f.time.between(onset, pd.Timestamp(event.end_time) + pd.Timedelta(minutes=30))
            expected = EVENT_TYPE_TO_DIAGNOSIS[event.event_type]

            def delay(mask):
                hits = f.time[window & mask]
                return (hits.iloc[0] - onset).total_seconds() / 60 if len(hits) else None

            records.append(
                dict(
                    seed=seed,
                    group=group,
                    rule=label,
                    event=event.event_id,
                    type=json.loads(event.params)["subtype"],
                    start=event.start_time,
                    any_min=delay(diag.ne("normal") | flags),
                    correct_min=delay(diag.eq(expected)),
                    leak_flag_during_sensor=bool(
                        event.event_type != "leak" and (window & diag.eq("leak_suspected")).any()
                    ),
                )
            )
        if group == "healthy":
            leak = diag[score].eq("leak_suspected")
            actionable = ~diag[score].isin(["normal", "sensor_spike"])
            records.append(
                dict(
                    seed=seed,
                    group=group,
                    rule=label,
                    weeks=4,
                    leak_episodes=int((leak & ~leak.shift(fill_value=False)).sum()),
                    actionable_episodes=int(
                        (actionable & ~actionable.shift(fill_value=False)).sum()
                    ),
                )
            )
    return records


if __name__ == "__main__":
    bundle = AnomalyBundle.load(ROOT / "models/serving_cache/wlm-anomaly-iforest")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sustained", action="store_true")
    sustained = parser.parse_args().sustained
    rule = sustained_loss if sustained else drawdown
    results = []
    for group, first, num in [
        ("original", 781401, 0 if sustained else 3),
        ("fresh", 783001 if sustained else 782001, 6),
        ("healthy", 783101 if sustained else 782101, 4),
    ]:
        if not num:
            continue
        batch = []
        for seed in range(first, first + num):
            batch.extend(evaluate(seed, group, bundle, rule))
        results.extend(batch)
        frame = pd.DataFrame(batch)
        if group == "healthy":
            print(frame.groupby("rule")[["leak_episodes", "actionable_episodes"]].sum())
        else:
            limit = frame.type.map({"slow": 360}).fillna(60)
            frame["timely"] = frame.correct_min.le(limit)
            frame["any_timely"] = frame.any_min.le(limit)
            print(
                group,
                frame.groupby(["type", "rule"]).agg(
                    n=("event", "size"),
                    any_hits=("any_min", "count"),
                    early=("any_timely", "sum"),
                    correct=("correct_min", "count"),
                    timely=("timely", "sum"),
                    wrong_leak=("leak_flag_during_sensor", "sum"),
                ),
                flush=True,
            )
    filename = "burst_sustained.json" if sustained else "burst_response_development.json"
    (ROOT / "reports/success" / filename).write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
