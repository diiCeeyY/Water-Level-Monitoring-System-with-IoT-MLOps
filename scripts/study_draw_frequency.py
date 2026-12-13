"""Paired synthetic test of a causal draw-frequency change detector."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import prepare_shift_windows as windows
from study_shift_deadlines import load, score

STAGES = {"calibrate": ("2034-01-01", 871000, 8), "evaluate": ("2034-04-01", 872000, 16)}
OUT = windows.ROOT / "reports/success/draw_frequency"


def prepare_one(task):
    stage, cache, index = task
    windows.STAGES.update(STAGES)
    windows.prepare(stage, cache, [index])


def prepare(stage, cache):
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare_one, [(stage, cache, i) for i in range(STAGES[stage][2])]))


def draw_score(frame):
    """Capped estimated draw counts. Compare to the same intervals on prior days."""
    counts = (frame.meter.diff().clip(0, 24) / 8).round()
    prior = pd.concat([counts.shift(96 * i) for i in range(1, 8)], axis=1)
    expected = prior.mean(axis=1).clip(lower=0.15).where(prior.count(axis=1) >= 5)
    # Approximate Poisson log likelihood ratio at four times the typical rate.
    evidence = counts * np.log(4) - 3 * expected
    return pd.concat([evidence.rolling(n).sum() for n in (4, 8, 16)], axis=1).max(axis=1)


def candidate(runs, limit):
    for frame, meta, start in runs:
        high = frame.score.ge(windows.THRESHOLD)
        confirmed = (high & frame.eligible & frame.level.gt(15)).rolling(3).sum().eq(3)
        trigger = high & (confirmed | frame.level.le(25))
        if limit is not None:
            trigger |= frame.draw_score.ge(limit)
        # Reuse the original recurrence, quality, cooldown and event matcher.
        yield frame.assign(score=trigger.astype(float)), meta, start


def summarize(runs, limit):
    result = score(list(candidate(runs, limit)), None)
    return {k: v for k, v in result.items() if k != "runs"}


def fingerprint():
    files = [
        Path(__file__),
        windows.ROOT / "scripts/study_shift_deadlines.py",
        windows.ROOT / "scripts/prepare_shift_windows.py",
    ]
    return {
        **windows.hashes(),
        **{
            f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in files
        },
    }


def run(stage, cache):
    windows.STAGES.update(STAGES)
    protocol = OUT / "protocol.json"
    if stage == "evaluate":
        frozen = json.loads(protocol.read_text())
        assert frozen["hashes"] == fingerprint()
        assert frozen["stages"] == json.loads(json.dumps(STAGES))
        limit = frozen["limit"]
    runs = list(load(stage, cache))
    for frame, _, _ in runs:
        frame["draw_score"] = draw_score(frame)
    if stage == "calibrate":
        trials = [dict(limit=x, **summarize(runs, x)) for x in (4, 6, 8, 10, 12, 14, 16)]
        valid = [t for t in trials if t["ordinary_rate"] <= 1]
        if not valid:
            raise ValueError("No threshold met the ordinary budget")
        best = max(
            valid,
            key=lambda t: (
                t["first_timely"],
                t["post_change_timely"],
                t["timely"],
                -t["ordinary_false"],
                t["limit"],
            ),
        )
        limit = best["limit"]
        windows.json_write(
            protocol,
            dict(
                stages=STAGES,
                hashes=fingerprint(),
                trials=trials,
                limit=limit,
                selection="Budget <=1/week, maximize first responses, all responses, timely, "
                "then fewer false episodes and higher threshold.",
                advance="Budget <=1/week and more first responses than both comparators, "
                "without losing standard or post-change timely crossings against either.",
            ),
        )
    paths = {
        "previous_combined": score(runs, None),
        "confirmation_only": score(list(candidate(runs, None)), None),
        "frequency": score(list(candidate(runs, limit)), None),
    }
    summary = {k: {a: b for a, b in row.items() if a != "runs"} for k, row in paths.items()}
    f = summary["frequency"]
    passed = f["ordinary_rate"] <= 1 and all(
        f["first_timely"] > other["first_timely"]
        and f["post_change_timely"] >= other["post_change_timely"]
        and f["timely"] >= other["timely"]
        for key, other in summary.items()
        if key != "frequency"
    )
    windows.json_write(OUT / f"{stage}.json", dict(summary=summary, passed=passed, paths=paths))
    print(limit, passed, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.stage, args.cache)
    run(args.stage, args.cache)
