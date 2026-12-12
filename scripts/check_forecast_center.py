"""Fresh follow-up restricted to ordinary stationary synthetic operation."""

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd
from prepare_level_study import (
    OUT,
    ROOT,
    align,
    generate_dataset,
    generation_params,
    load_bundle,
    load_tank_config,
    resample_to_grid,
)
from study_level_ablation import (
    TARGET,
    combine,
    components,
    digest,
    fingerprints,
    json_write,
    read,
    summarize,
)

STAGES = {"calibration": ("2032-01-01", 851000, 4), "evaluation": ("2032-04-01", 852000, 6)}


def centered(p, reference, hours, strength):
    """Use strictly previous issued forecasts from this single sequence."""
    prior = p.shift(1).rolling(hours * 4, min_periods=hours * 4).mean()
    return (p - strength * (prior - reference)).clip(0, 100)


def generate(stage, cache):
    date, first, n = STAGES[stage]
    bundle = load_bundle()
    stamp = pd.Timestamp(date, tz="UTC")
    for seed in range(first, first + n):
        cfg = generation_params(seed, 37, [14, 21, 2])
        cfg["start_time"] = stamp.isoformat()
        raw, events = generate_dataset(cfg, load_tank_config(ROOT / "config/tank.yaml"))
        assert events.empty
        grid = resample_to_grid(raw)
        # Two overlapping blocks give a full week of prior forecasts after warmup.
        history = align(grid, bundle, stamp)
        test = align(grid, bundle, stamp + pd.Timedelta(days=7))
        history = history[history.time < test.time.min()].copy()
        history["week"] = 0
        frame = pd.concat([history, test], ignore_index=True)
        assert (
            len(frame) == 28 * 96 and frame.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        )
        frame["seed"] = seed
        frame.to_parquet(cache / f"{seed}.parquet", index=False)
        print(seed, flush=True)


def load(stage, cache):
    _, first, n = STAGES[stage]
    frame = pd.concat(
        [pd.read_parquet(cache / f"{s}.parquet") for s in range(first, first + n)],
        ignore_index=True,
    )
    frozen = json.loads((OUT / "protocol.json").read_text())
    assert frozen["hashes"] == fingerprints()
    models = json.loads(gzip.decompress((OUT / "models.json.gz").read_bytes()))
    components(frame, models)
    combine(frame, frozen["weight"])
    frame["uncentered"] = frame.level_added
    frame["naive"] = frame.level
    return frame


def apply(frame, reference, hours, strength):
    f = frame.copy()
    f["level_added"] = frame.groupby("seed").uncentered.transform(
        lambda p: centered(p, reference, hours, strength)
    )
    f = f[f.week > 0].copy()
    f["refit"] = f.uncentered
    return f


def fingerprints_center():
    return dict(
        inputs=fingerprints(),
        script=digest(Path(__file__)),
        original_protocol=digest(OUT / "protocol.json"),
    )


def run(stage, cache):
    directory = OUT / "center"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "protocol.json"
    if stage == "evaluation":
        frozen = json.loads(path.read_text())
        assert frozen["hashes"] == fingerprints_center()
    generate(stage, cache)
    f = load(stage, cache)
    if stage == "calibration":
        reference = float(read("fit", cache)[TARGET].mean())
        trials = []
        for hours in [24, 48, 72]:
            for strength in [0.0, 0.25, 0.5, 0.75, 1.0]:
                stats = summarize(apply(f, reference, hours, strength))
                trials.append(
                    dict(
                        hours=hours,
                        strength=strength,
                        bias_passes=stats["weekly_bias_passes"]["level_added"],
                        passes=stats["all_gates"],
                        pooled=stats["pooled"]["level_added"],
                    )
                )
        selected = min(
            trials,
            key=lambda t: (-t["bias_passes"], -t["passes"], t["pooled"]["mae"], t["strength"]),
        )
        frozen = dict(
            reference=reference,
            stages=STAGES,
            hashes=fingerprints_center(),
            trials=trials,
            selected=selected,
            selection="Maximize bias passes, then full passes, then minimize MAE and strength.",
            gate="Same four gates in every week as the original study. Stationary simulation only.",
        )
        json_write(path, frozen)
        print(reference, selected)
        return
    trial = frozen["selected"]
    final = apply(f, frozen["reference"], trial["hours"], trial["strength"])
    # Reuse the comparison functions but name both arms explicitly in the report.
    stats = summarize(final)
    stats["advance"] = stats["all_gates"] == len(stats["weekly"])
    stats["protocol_hash"] = digest(path)
    payload = final[
        ["seed", "week", "time", "level", TARGET, "incumbent", "naive", "uncentered", "level_added"]
    ].rename(columns={"level_added": "centered"})
    (directory / "origins.csv.gz").write_bytes(
        gzip.compress(payload.to_csv(index=False, lineterminator="\n").encode(), mtime=0)
    )
    stats["origins_hash"] = digest(directory / "origins.csv.gz")
    stats = json.loads(
        json.dumps(stats)
        .replace('"refit":', '"uncentered":')
        .replace('"level_added":', '"centered":')
    )
    json_write(directory / "evaluation.json", stats)
    print(stats["weekly_gate_passes"], stats["all_gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.cache)
