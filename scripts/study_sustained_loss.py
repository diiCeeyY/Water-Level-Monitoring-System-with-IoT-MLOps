"""Offline generic sustained-loss signal. Does not identify the cause of a draw."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import study_leak_timing as base
from study_level_ablation import digest, json_write

OUT = base.ROOT / "reports/success/sustained_loss"
STAGES = {
    "calibration": ("2038-01-01", 911000, 6, 6),
    "evaluation": ("2038-04-01", 912000, 10, 8),
    "stress": ("2038-07-01", 913000, 6, 6),
}
BUNDLE = base.ROOT / "models/serving_cache/wlm-anomaly-iforest"


def build(task):
    stage, cache, i = task
    base.STAGES[stage] = STAGES[stage]
    bundle = base.AnomalyBundle.load(BUNDLE)
    raw, grid, events = base.generate(stage, i, bundle)
    x = base.trailing_features(raw, grid.time)
    base.predict(x)
    # Slow and fast evidence are lower-tail declines in pump-free windows.
    grid["fast_floor"] = x["burst_10_0.25"]
    grid["slow_floor"] = x["slow_45_0.25"]
    for k in ("burst", "slow"):
        grid[k] = x[k]
    seed = STAGES[stage][1] + i
    grid.to_parquet(cache / f"{seed}.parquet", index=False)
    json_write(cache / f"{seed}.json", events)
    return seed


def prepare(stage, cache):
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(build, [(stage, cache, i) for i in range(sum(STAGES[stage][2:]))])))


def signal(frame, fast, slow, burst_score, slow_score):
    eligible = frame.current.isin(["normal", "unexpected_consumption"])
    burst = frame.burst.ge(burst_score) & frame.fast_floor.ge(fast)
    gradual = frame.slow.ge(slow_score) & frame.slow_floor.ge(slow)
    return (eligible & (burst | gradual)).to_numpy()


def event_delay(times, mask, ev):
    onset, end = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
    inside = (times.ge(onset) & times.lt(end)).to_numpy()
    starts = mask & inside & ~np.r_[False, mask[:-1]]
    votes = mask & inside & np.maximum.accumulate(starts)
    confirmed = base.confirmation(mask)
    new_confirmed = confirmed & ~np.r_[False, confirmed[:-1]] & base.confirmation(votes)

    def delay(hits):
        idx = np.flatnonzero(hits & inside)
        return None if not len(idx) else (times.iloc[idx[0]] - onset).total_seconds() / 60

    return dict(**ev, flag=delay(starts), confirmation=delay(new_confirmed))


def load(stage, cache):
    stamp, first, n, c = STAGES[stage]
    runs = []
    for seed in range(first, first + n + c):
        f = pd.read_parquet(cache / f"{seed}.parquet")
        events = json.loads((cache / f"{seed}.json").read_text())
        assert f.seed.eq(seed).all() and len(f) == 2688
        assert f.time.iloc[0] == pd.Timestamp(stamp, tz="UTC") + pd.Timedelta(days=3)
        assert f.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        assert bool(events) == (seed < first + n)
        runs.append((f, events))
    return runs


def score(runs, choice):
    controls = []
    rows = []
    for f, events in runs:
        current = f.current.eq("leak_suspected").to_numpy()
        if choice == "current":
            mask = current
        elif choice == "prior":
            mask = (
                current
                | (
                    f.current.isin(["normal", "unexpected_consumption"])
                    & (f.burst.ge(0.98) | f.slow.ge(0.95))
                ).to_numpy()
            )
        else:
            mask = signal(f, **choice)
        if not events:
            controls.append(
                dict(
                    seed=int(f.seed.iloc[0]),
                    flags=base.episodes(mask),
                    confirmations=base.episodes(base.confirmation(mask)),
                )
            )
        rows.extend(event_delay(f.time, mask, e) for e in events)
    weeks = 4 * len(controls)
    summary = dict(
        control_weeks=weeks,
        flag_rate=sum(c["flags"] for c in controls) / weeks,
        confirmation_rate=sum(c["confirmations"] for c in controls) / weeks,
    )
    for kind in sorted({e["kind"] for e in rows}):
        group = [e for e in rows if e["kind"] == kind]
        result = {"events": len(group)}
        for key in ["flag", "confirmation"]:
            delays = [e[key] for e in group if e[key] is not None]
            result[key] = len(delays)
            if kind in base.LIMITS:
                result[key + "_timely"] = sum(d <= base.LIMITS[kind] for d in delays)
        summary[kind] = result
    return dict(summary=summary, controls=controls, events=rows)


def fingerprints():
    files = [
        Path(__file__),
        BUNDLE / "profile.json",
        BUNDLE / "detector.joblib",
        base.ROOT / "src/wlm/features/grid.py",
        base.ROOT / "src/wlm/models/anomaly.py",
    ]
    return {**base.hashes(), **{p.name: digest(p) for p in files}}


def run(stage, cache, generate):
    protocol = OUT / "protocol.json"
    if stage != "calibration":
        frozen = json.loads(protocol.read_text())
        assert fingerprints() == frozen["hashes"]
        choice = frozen["choice"]
    if generate:
        prepare(stage, cache)
    runs = load(stage, cache)
    if stage == "calibration":
        trials = []
        for b, s in [(0.98, 0.95), (0.99, 0.95), (0.995, 0.95), (0.995, 0.98), (0.999, 0.99)]:
            for fast in (0, 4, 7, 9):
                for slow in (0, 2, 3, 4, 5):
                    opt = dict(fast=fast, slow=slow, burst_score=b, slow_score=s)
                    stats = score(runs, opt)["summary"]
                    trials.append(dict(choice=opt, **stats))
        feasible = [t for t in trials if t["flag_rate"] <= 0.5 and t["confirmation_rate"] <= 0.25]

        def rank(t):
            hits = [t[k]["confirmation_timely"] for k in base.LIMITS]
            return min(hits), sum(hits), -t["confirmation_rate"], -t["flag_rate"]

        if not feasible:
            raise ValueError("No candidate within both control budgets")
        choice = max(feasible, key=rank)["choice"]
        json_write(
            protocol,
            dict(
                hashes=fingerprints(),
                stages=STAGES,
                trials=trials,
                choice=choice,
                extension="First 20 failed budget. Added 80 stricter calibration trials.",
                selection="Maximize worst then total hits, minimize confirmed then raw rates.",
                gates="<=0.5 raw and <=0.25 confirmed episodes/week separately on ordinary "
                "and elevated controls. Require >=90% timely confirmations per leak subtype. "
                "Surges are usage events and must never be called confirmed leaks.",
            ),
        )
    results = {
        k: score(runs, v) for k, v in dict(current="current", prior="prior", generic=choice).items()
    }
    json_write(OUT / f"{stage}.json", dict(protocol_hash=digest(protocol), results=results))
    print(stage, choice, results["generic"]["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.cache, args.prepare)
