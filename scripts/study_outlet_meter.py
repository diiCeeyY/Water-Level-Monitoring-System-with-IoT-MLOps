"""Offline simulated outlet meter. Never infer leaks from simulator labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import study_sustained_loss as tank
from study_level_ablation import digest, json_write

from wlm.data.generator import generate_dataset_with_water_balance

base = tank.base
OUT = base.ROOT / "reports/success/outlet_meter"
STAGES = {
    "calibration": ("2039-01-01", 921000, 6, 6),
    "evaluation": ("2039-04-01", 922000, 10, 8),
    "stress": ("2039-07-01", 923000, 6, 6),
}


def totalizer(draw, seed):
    """A reading at t includes only completed intervals ending at or before t."""
    rng = np.random.default_rng(seed + 1000000)
    gain = rng.uniform(0.98, 1.02)
    liters = draw.to_numpy() * gain * np.maximum(0, 1 + rng.normal(0, 0.02, len(draw)))
    observed = pd.Series(liters, index=draw.index).cumsum().shift(1, fill_value=0).round(1)
    missing = rng.random(len(draw)) < 0.01
    for i in rng.integers(0, len(draw) - 12, 5):
        missing[i : i + 12] = True
    return observed.mask(missing)


def rates(raw, meter, times):
    """Estimate unexplained loss from noisy observations over pump-free intervals."""
    x = raw.set_index(pd.to_datetime(raw.ts, utc=True)).sort_index().asfreq("min")
    idle = x.pump_on.eq(False) & x.sensor_ok.eq(True) & x.volume_l.notna()
    residual = (x.volume_l + meter.reindex(x.index)).where(idle)
    result = {}
    for key, span, width in [("fast", 15, 5), ("slow_rate", 120, 15)]:
        avg = residual.rolling(width, min_periods=width - 1).mean()
        clear = idle.rolling(span + width).sum().eq(span + width)
        rate = (avg.shift(span) - avg) * 60 / span
        result[key] = rate.where(clear & residual.notna()).reindex(times).to_numpy()
    return pd.DataFrame(result)


def build(task):
    stage, cache, i = task
    base.STAGES[stage] = STAGES[stage]
    seed = STAGES[stage][1] + i
    meters = {}

    def simulate(cfg, config):
        raw, labels, balance = generate_dataset_with_water_balance(cfg, config)
        flows = balance.set_index("time")
        # Two distinct physical placements. Only noisy counter readings leave here.
        meters["outlet"] = totalizer(flows.consumption_l, seed)
        meters["upstream"] = totalizer(flows.consumption_l + flows.leak_l, seed)
        return raw, labels

    with patch.object(base, "generate_dataset", simulate):
        raw, grid, events = base.generate(stage, i, base.AnomalyBundle.load(tank.BUNDLE))
    x = base.trailing_features(raw, grid.time)
    base.predict(x)
    grid["fast_floor"] = x["burst_10_0.25"]
    grid["slow_floor"] = x["slow_45_0.25"]
    grid[["burst", "slow"]] = x[["burst", "slow"]]
    for key, m in meters.items():
        r = rates(raw, m, grid.time)
        grid[key + "_fast"] = r.fast
        grid[key + "_slow"] = r.slow_rate
    grid.to_parquet(cache / f"{seed}.parquet", index=False)
    json_write(cache / f"{seed}.json", events)
    return seed


def prepare(stage, cache):
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(build, [(stage, cache, i) for i in range(sum(STAGES[stage][2:]))])))


def detect(f, location, fast, slow):
    good = f.current.isin(["normal", "leak_suspected", "unexpected_consumption"])
    return (good & (f[location + "_fast"].ge(fast) | f[location + "_slow"].ge(slow))).to_numpy()


def score(runs, location, choice):
    rows = []
    controls = []
    for f, events in runs:
        mask = detect(f, location, **choice)
        if not events:
            controls.append(
                dict(
                    seed=int(f.seed.iloc[0]),
                    flags=base.episodes(mask),
                    confirmations=base.episodes(base.confirmation(mask)),
                )
            )
        rows.extend(tank.event_delay(f.time, mask, e) for e in events)
    weeks = 4 * len(controls)
    stats = dict(
        control_weeks=weeks,
        flag_rate=sum(c["flags"] for c in controls) / weeks,
        confirmation_rate=sum(c["confirmations"] for c in controls) / weeks,
    )
    for kind in sorted({ev["kind"] for ev in rows}):
        group = [e for e in rows if e["kind"] == kind]
        x = dict(events=len(group))
        for key in ("flag", "confirmation"):
            delays = [e[key] for e in group if e[key] is not None]
            x[key] = len(delays)
            if kind in base.LIMITS:
                x[key + "_timely"] = sum(d <= base.LIMITS[kind] for d in delays)
        stats[kind] = x
    return dict(summary=stats, events=rows, controls=controls)


def run(stage, cache, generate):
    reference = tank.OUT / "protocol.json"
    old = json.loads(reference.read_text())
    assert old["hashes"] == tank.fingerprints()
    hashes = dict(script=digest(Path(__file__)), baseline=digest(reference))
    protocol = OUT / "protocol.json"
    if stage != "calibration":
        frozen = json.loads(protocol.read_text())
        assert frozen["hashes"] == hashes
        choice = frozen["choice"]
    if generate:
        prepare(stage, cache)
    tank.STAGES[stage] = STAGES[stage]
    runs = tank.load(stage, cache)
    if stage == "calibration":
        trials = []
        for fast in (20, 25, 30, 35, 40):
            for slow in (2, 2.5, 3, 3.5, 4):
                options = dict(fast=fast, slow=slow)
                trials.append(dict(choice=options, **score(runs, "outlet", options)["summary"]))
        valid = [t for t in trials if t["flag_rate"] <= 0.5 and t["confirmation_rate"] <= 0.25]

        def rank(t):
            hits = [t[k]["confirmation_timely"] for k in base.LIMITS]
            return min(hits), sum(hits), -t["confirmation_rate"], -t["flag_rate"]

        if not valid:
            raise ValueError("No threshold pair met calibration limits")
        choice = max(valid, key=rank)["choice"]
        json_write(
            protocol,
            dict(
                stages=STAGES,
                hashes=hashes,
                trials=trials,
                choice=choice,
                selection="Maximize worst then total hits, minimize confirmed then raw rate.",
                criteria="At least 90% timely confirmations per leak type, <=0.5 raw and <=0.25 "
                "confirmed episodes/week on each control group. Zero confirmed surge mislabels.",
            ),
        )
    results = {k: score(runs, k, choice) for k in ("outlet", "upstream")}
    results["tank_only"] = tank.score(runs, old["choice"])
    json_write(OUT / f"{stage}.json", dict(protocol_hash=digest(protocol), results=results))
    print(stage, choice, results["outlet"]["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.cache, args.prepare)
