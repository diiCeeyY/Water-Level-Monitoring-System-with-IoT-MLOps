"""Offline leak timing experiment. Train, calibrate, then evaluate on disjoint scenarios."""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from evaluate_anomaly_timing import COUNTS, ROOT, signals

from wlm.data.generator import generate_dataset
from wlm.features.anomaly import build_anomaly_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import AnomalyBundle
from wlm.models.rules import diagnose_dataframe
from wlm.tank import load_tank_config

# Each seed is a separate 28-day deployment after three warmup days.
STAGES = {
    "fit": ("2028-01-01", 811000, 10, 2),
    "calibrate": ("2028-03-01", 812000, 6, 4),
    "evaluate": ("2028-05-01", 813000, 8, 6),
    "stress": ("2028-07-01", 814000, 4, 4),
}
OUT = ROOT / "reports/success/leak_timing"
LIMITS = {"burst": 60, "slow": 360}


def generate(stage, i, bundle):
    date, first, n, _ = STAGES[stage]
    start = pd.Timestamp(date, tz="UTC")
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]
    counts = COUNTS if i < n else {}
    if stage == "stress":
        if i < n:
            counts = {"consumption_surge": 6}
        else:
            cfg["daily_consumption_multiplier"] = 2.5
    cfg.update(
        seed=first + i,
        start_time=start.isoformat(),
        days=32,
        split={"names": ["warmup", "evaluation", "tail"], "days": [3, 28, 1]},
        event_catalogue={
            k: dict(cfg["event_catalogue"][k], split_counts=[0, v, 0]) for k, v in counts.items()
        },
    )
    raw, labels = generate_dataset(cfg, load_tank_config(ROOT / "config/tank.yaml"))
    assert len(labels) == sum(counts.values())
    grid = resample_to_grid(raw)
    features = build_anomaly_features(grid, raw=raw, profile=bundle.profile)
    flags = bundle.detector.predict(features)
    current = diagnose_dataframe(features, flags)
    burst, slow = signals(raw, features.time)
    frame = pd.DataFrame(
        {
            "time": features.time,
            "current": current,
            "old_burst": burst,
            "old_slow": slow,
            "seed": first + i,
            "control": i >= n,
        }
    )
    frame["label"] = "none"
    frame["age"] = -1.0
    events = []
    for ev in labels.itertuples():
        onset, end = pd.Timestamp(ev.start_time), pd.Timestamp(ev.end_time)
        key = json.loads(ev.params).get("subtype", ev.event_type)
        if ev.event_type == "consumption_surge":
            key = "surge"
        active = frame.time.ge(onset) & frame.time.lt(end)
        assert (frame.loc[active, "label"] == "none").all()
        frame.loc[active, "label"] = key
        frame.loc[active, "age"] = (frame.loc[active, "time"] - onset).dt.total_seconds() / 60
        events.append(dict(seed=first + i, kind=key, start=ev.start_time, end=ev.end_time))
    frame = frame[
        frame.time.ge(start + pd.Timedelta(days=3)) & frame.time.lt(start + pd.Timedelta(days=31))
    ]
    assert len(frame) == 2688
    return raw, frame.reset_index(drop=True), events


def prepare(stage, cache):
    cache.mkdir(parents=True, exist_ok=True)
    bundle = AnomalyBundle.load(ROOT / "models/serving_cache/wlm-anomaly-iforest")
    _, first, n, c = STAGES[stage]
    for i in range(n + c):
        raw, frame, events = generate(stage, i, bundle)
        raw.to_parquet(cache / f"{first + i}.parquet", index=False)
        frame.to_parquet(cache / f"{first + i}_grid.parquet", index=False)
        (cache / f"{first + i}.json").write_text(json.dumps(events))
        print(first + i, flush=True)


def trailing_features(raw, times):
    """Trailing loss distributions, excluding intervals spanning a pump or gap."""
    data = raw.set_index(pd.to_datetime(raw.ts, utc=True)).sort_index()
    if data.device_id.nunique() != 1:
        raise ValueError("expected one device")
    minute = data.resample("1min", closed="right", label="right")
    v = data.volume_l.where(data.sensor_ok).resample("1min", closed="right", label="right").median()
    idle = minute.pump_on.max().eq(0) & v.notna()
    result = {}
    # A persistent loss shifts even low quantiles. Discrete draws primarily
    # raise the upper tail and increase dispersion between neighboring slopes.
    for width, span, lags in [("burst", 30, [3, 6, 10, 15]), ("slow", 300, [6, 12, 24, 45, 75])]:
        for lag in lags:
            avg = max(2, lag // 2)
            smoothed = v.rolling(avg).mean()
            good = idle.rolling(lag + avg).min().eq(1)
            delta = (smoothed.shift(lag) - smoothed).where(good)
            length = span - lag - avg + 1
            window = delta.rolling(length, min_periods=max(5, length // 3))
            prefix = f"{width}_{lag}_"
            for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
                result[prefix + str(p)] = window.quantile(p).reindex(times).to_numpy()
            result[prefix + "std"] = window.std().reindex(times).to_numpy()
            result[prefix + "rough"] = (
                delta.diff(avg)
                .abs()
                .rolling(length, min_periods=5)
                .median()
                .reindex(times)
                .to_numpy()
            )
        result[width + "_usable"] = idle.rolling(span).mean().reindex(times).ge(0.75).to_numpy()
    return pd.DataFrame(result)


def dataset(stage, cache):
    _, first, n, c = STAGES[stage]
    frames, events = [], []
    for seed in range(first, first + n + c):
        raw = pd.read_parquet(cache / f"{seed}.parquet")
        frame = pd.read_parquet(cache / f"{seed}_grid.parquet")
        events.extend(json.loads((cache / f"{seed}.json").read_text()))
        frames.append(pd.concat([frame, trailing_features(raw, frame.time)], axis=1))
    return pd.concat(frames, ignore_index=True), events


def fit(frame):
    for kind, age in [("burst", 30), ("slow", 300)]:
        cols = [c for c in frame if c.startswith(kind + "_") and not c.endswith("_usable")]
        target = frame.label.eq(kind) & frame.age.ge(age)
        use = (target | frame.label.eq("none")) & frame[kind + "_usable"]
        model = lgb.LGBMClassifier(
            n_estimators=85,
            num_leaves=9,
            min_child_samples=20,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=93,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(frame.loc[use, cols], target[use])
        model.booster_.save_model(str(OUT / f"{kind}.txt"))


def predict(frame):
    for k in LIMITS:
        model = lgb.Booster(model_file=str(OUT / f"{k}.txt"))
        frame[k] = np.where(
            frame[k + "_usable"], model.predict(frame[model.feature_name()], num_threads=2), 0.0
        )
    return frame


def confirmation(mask):
    # One invocation per seed. Do not carry votes between independent scenarios.
    return mask.astype(int) + np.r_[0, mask[:-1]] + np.r_[0, 0, mask[:-2]] >= 2


def episodes(mask):
    return int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))


def compare(frame, events, thresholds):
    results = []
    controls = []
    for seed, part in frame.groupby("seed"):
        current = part.current.eq("leak_suspected").to_numpy()
        eligible = part.current.isin(["normal", "unexpected_consumption"]).to_numpy()
        new = eligible & (
            (part.burst.to_numpy() >= thresholds["burst"])
            | (part.slow.to_numpy() >= thresholds["slow"])
        )
        for name, mask in {
            "current": current,
            "previous": current | (eligible & (part.old_burst | part.old_slow).to_numpy()),
            "revised": current | new,
        }.items():
            confirmed = confirmation(mask)
            if part.control.iloc[0]:
                controls.append(
                    dict(
                        seed=int(seed),
                        variant=name,
                        episodes=episodes(mask),
                        confirmed=episodes(confirmed),
                        positive_grids=int(mask.sum()),
                        additional=episodes(mask & ~current),
                    )
                )
            for ev in events:
                if ev["seed"] != seed:
                    continue
                onset, end = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
                in_event = (part.time.ge(onset) & part.time.lt(end)).to_numpy()

                def first(signal, eligible_start):
                    # Require a new episode after onset. A pre-existing flag
                    # cannot satisfy the timing criterion.
                    hits = np.flatnonzero(eligible_start & signal & ~np.r_[False, signal[:-1]])
                    return (
                        int((part.time.iloc[hits[0]] - onset).total_seconds() / 60)
                        if len(hits)
                        else None
                    )

                # Require a new confirmation with two votes following a new
                # in-event flag. Avoid credit from votes before the onset.
                new_start = mask & in_event & ~np.r_[False, mask[:-1]]
                votes = mask & in_event & np.maximum.accumulate(new_start)
                results.append(
                    dict(
                        **ev,
                        variant=name,
                        delay=first(mask, in_event),
                        confirmed_delay=first(confirmed, in_event & confirmation(votes)),
                    )
                )
    summary = {}
    for name in ["current", "previous", "revised"]:
        rows = [e for e in results if e["variant"] == name]
        group = [e for e in controls if e["variant"] == name]
        summary[name] = {
            "control_weeks": 4 * len(group),
            **{
                k: sum(r[k] for r in group)
                for k in ["episodes", "confirmed", "additional", "positive_grids"]
            },
        }
        for k in sorted({r["kind"] for r in rows}):
            sub = [e for e in rows if e["kind"] == k]
            summary[name][k] = {
                "n": len(sub),
                "flagged": sum(e["delay"] is not None for e in sub),
                "confirmed": sum(e["confirmed_delay"] is not None for e in sub),
            }
            if k in LIMITS:
                for col in ["delay", "confirmed_delay"]:
                    summary[name][k][col + "_timely"] = sum(
                        e[col] is not None and e[col] <= LIMITS[k] for e in sub
                    )
    return dict(summary=summary, events=results, controls=controls)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def calibrate(frame, events):
    thresholds = {}
    search = []
    baseline = compare(frame, events, dict(burst=2, slow=2))["summary"]["current"]
    for k in LIMITS:
        choices = []
        for value in [0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01]:
            trial = dict(burst=2, slow=2)
            trial[k] = value
            stats = compare(frame, events, trial)["summary"]["revised"]
            search.append(dict(kind=k, value=value, metrics=stats))
            if stats["additional"] <= 4 and stats["confirmed"] <= baseline["confirmed"] + 2:
                choices.append(
                    (
                        stats[k]["confirmed_delay_timely"],
                        stats[k]["delay_timely"],
                        -stats["additional"],
                        value,
                    )
                )
        thresholds[k] = max(choices)[-1]
    return thresholds, search


def run(stage, cache, reuse):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol.json"
    if stage in ("evaluate", "stress"):
        freeze = json.loads(protocol.read_text())
        assert freeze["hashes"] == hashes(), "experiment changed after calibration"
    if not reuse:
        prepare(stage, cache)
    frame, events = dataset(stage, cache)
    if stage == "fit":
        fit(frame)
        return
    predict(frame)
    if stage == "calibrate":
        thresholds, search = calibrate(frame, events)
        freeze = dict(
            thresholds=thresholds,
            search=search,
            stages=STAGES,
            hashes=hashes(),
            limits_minutes=LIMITS,
            confirmation="2 of last 3 grid decisions",
            research_target=(
                "Improve timely counts on both leak types vs current, at most 0.5 added "
                "raw episodes/week and 0.25 extra confirmed episodes/week on ordinary "
                "controls. Stress reported separately."
            ),
        )
        protocol.write_text(json.dumps(freeze, indent=2) + "\n")
    result = compare(frame, events, freeze["thresholds"])
    result.update(stage=stage, protocol_sha256=digest(protocol), thresholds=freeze["thresholds"])
    (OUT / f"{stage}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(freeze["thresholds"], result["summary"], flush=True)


def hashes():
    files = [
        Path(__file__),
        ROOT / "params.yaml",
        ROOT / "config/tank.yaml",
        ROOT / "scripts/evaluate_anomaly_timing.py",
        ROOT / "src/wlm/models/rules.py",
        ROOT / "src/wlm/data/generator.py",
        ROOT / "src/wlm/features/anomaly.py",
        OUT / "burst.txt",
        OUT / "slow.txt",
    ]
    return {str(p.relative_to(ROOT).as_posix()): digest(p) for p in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.cache, args.reuse)
