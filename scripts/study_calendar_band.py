"""Offline paired comparison of mean and median forecasts at 60-70% level."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import study_calendar_level as calendar
from study_level_ablation import TARGET, digest, json_write, metrics

OUT = calendar.OUT / "band"
STAGES = {
    "calibration": ("2036-01-01", 891000, 8),
    "evaluation": ("2036-04-01", 892000, 12),
    "replication": ("2036-07-01", 893000, 12),
}


def generate(task):
    stage, cache, indices = task
    calendar.source.STAGES[stage] = STAGES[stage]
    calendar.source.prepare(stage, cache, indices)


def prepare(stage, cache):
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                generate, [(stage, cache, list(range(i, STAGES[stage][2], 4))) for i in range(4)]
            )
        )


def adjust(level, baseline, mean, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Weight outside [0,1]")
    inside = (level >= 60) & (level < 70)
    return np.where(inside, baseline + weight * (mean - baseline), baseline)


def evaluate(f, weight):
    f = f.copy()
    f["adjusted"] = adjust(f.level, f.original, f.l2, weight)
    outside = (f.level < 60) | (f.level >= 70)
    assert f.loc[outside, "adjusted"].equals(f.loc[outside, "original"])
    low = f.level < 40
    assert f.loc[low, "adjusted"].equals(f.loc[low, "incumbent"])
    names = ["incumbent", "naive", "original", "adjusted"]
    weekly = []
    for (seed, week), g in f.groupby(["seed", "week"]):
        assert len(g) == 672
        row = {k: metrics(g, k) for k in names}
        weekly.append(dict(seed=int(seed), week=int(week), **row))
    totals = {}
    for name in names:
        scores = [r[name] for r in weekly]
        biases = np.array([s["bias"] for s in scores])
        checks = []
        for row in weekly:
            x, base = row[name], row["incumbent"]
            checks.append(
                [
                    abs(x["bias"]) <= 3,
                    x["mae"] < row["naive"]["mae"],
                    x["mae"] < base["mae"],
                    not x["low_count"] or x["low_mae"] <= base["low_mae"],
                ]
            )
        checks = np.array(checks)
        totals[name] = dict(
            **metrics(f, name),
            weeks=len(weekly),
            high=int((biases > 3).sum()),
            low=int((biases < -3).sum()),
            worst=float(abs(biases).max()),
            bias_pass=int(checks[:, 0].sum()),
            beats_naive=int(checks[:, 1].sum()),
            beats_incumbent=int(checks[:, 2].sum()),
            low_pass=int(checks[:, 3].sum()),
            passes=int(checks.all(axis=1).sum()),
        )
    bands = {}
    for left, right in [(55, 60), (60, 70), (70, 75)]:
        g = f.loc[(f.level >= left) & (f.level < right)]
        bands[f"{left}-{right}"] = {k: metrics(g, k) for k in ("original", "adjusted")}
    return dict(weight=weight, summary=totals, bands=bands, weekly=weekly)


def provenance():
    path = calendar.OUT / "protocol.json"
    parent = json.loads(path.read_text())
    assert parent["weight"] == 0 and parent["hashes"] == calendar.hashes()
    return dict(script=digest(Path(__file__)), parent=digest(path))


def run(stage, cache, generate_data):
    hashes = provenance()
    protocol = OUT / "protocol.json"
    if stage != "calibration":
        frozen = json.loads(protocol.read_text())
        assert frozen["hashes"] == hashes
    if generate_data:
        prepare(stage, cache)
    calendar.STAGES[stage] = STAGES[stage]
    f = calendar.read(stage, cache)
    assert len(f) == STAGES[stage][2] * 2016
    calendar.predict(f)
    f["original"] = calendar.guard(f.level, f.incumbent, f.l1.clip(0, 100))
    if stage == "calibration":
        trials = []
        for w in (0, 0.25, 0.5, 0.75, 1):
            trial = evaluate(f, w)
            trials.append(dict(weight=w, **trial["summary"]["adjusted"]))
        selected = min(trials, key=lambda t: (-t["bias_pass"], -t["passes"], t["mae"], t["weight"]))
        json_write(
            protocol,
            dict(
                stages=STAGES,
                hashes=hashes,
                trials=trials,
                weight=selected["weight"],
                band="60 <= issue level < 70",
                selection="Maximize bias passes, then all passes, then minimize MAE and weight.",
                comparison="Report full mean in both periods regardless of selection.",
                gate="Every week of both windows must have absolute bias <=3 pp, MAE below "
                "naive and incumbent, and no worse issue-level <40% MAE than incumbent. "
                "Require nonzero weight and more bias passes than original in both periods.",
            ),
        )
        print(trials)
        return
    weight = frozen["weight"]
    result = evaluate(f, weight)
    result["full_mean"] = evaluate(f, 1.0)
    f["adjusted"] = adjust(f.level, f.original, f.l2, weight)
    cols = ["seed", "time", "week", "level", TARGET, "incumbent", "original", "l2", "adjusted"]
    path = OUT / f"{stage}.csv.gz"
    path.write_bytes(
        gzip.compress(f[cols].to_csv(index=False, lineterminator="\n").encode(), mtime=0)
    )
    result.update(protocol_hash=digest(protocol), origins_hash=digest(path))
    json_write(OUT / f"{stage}.json", result)
    print(stage, weight, result["summary"]["adjusted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.cache, args.prepare)
