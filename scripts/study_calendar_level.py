"""Offline 24h forecast with a fixed low-level guard and local calendar inputs."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import prepare_level_study as source
from study_level_ablation import TARGET, digest, json_write, metrics

STAGES = {
    "fit": ("2035-01-01", 881000, 24),
    "calibration": ("2035-04-01", 882000, 6),
    "evaluation": ("2035-07-01", 883000, 8),
    "replication": ("2035-10-01", 884000, 8),
}
OUT = source.OUT / "calendar"
FEATURES = [
    "level",
    "pump_frac_now",
    "pump_frac_1h",
    "outflow_lph_1h",
    "outflow_lph_6h",
    "local_sin",
    "local_cos",
    "weekend",
    "next_weekend",
]


def generate(task):
    stage, cache, indices = task
    source.STAGES[stage] = STAGES[stage]
    source.prepare(stage, cache, indices)


def prepare(stage, cache):
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                generate, [(stage, cache, list(range(i, STAGES[stage][2], 4))) for i in range(4)]
            )
        )


def inputs(frame):
    local = frame.time.dt.tz_convert("Africa/Casablanca")
    angle = 2 * np.pi * (local.dt.hour + local.dt.minute / 60) / 24
    tomorrow = (frame.time + pd.Timedelta(hours=24)).dt.tz_convert("Africa/Casablanca")
    return frame.assign(
        local_sin=np.sin(angle),
        local_cos=np.cos(angle),
        weekend=(local.dt.dayofweek >= 5).astype(int),
        next_weekend=(tomorrow.dt.dayofweek >= 5).astype(int),
    )[FEATURES]


def read(stage, cache):
    stamp, first, n = STAGES[stage]
    start = pd.Timestamp(stamp, tz="UTC") + pd.Timedelta(days=7)
    parts = []
    for seed in range(first, first + n):
        part = pd.read_parquet(cache / f"{seed}.parquet")
        assert part.seed.eq(seed).all() and part.time.is_unique
        assert part.time.ge(start).all() and part.time.lt(start + pd.Timedelta(days=21)).all()
        assert set(part.week) == {1, 2, 3}
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result["naive"] = result.level
    return result


def guard(level, incumbent, forecast):
    # Transition linearly above the pre-existing low-level boundary.
    w = np.clip((level - 40) / 10, 0, 1)
    return incumbent + w * (forecast - incumbent)


def train(frame):
    models = {}
    for loss in ("l1", "l2"):
        model = lgb.LGBMRegressor(
            objective="regression_" + loss,
            num_leaves=15,
            n_estimators=140,
            learning_rate=0.05,
            min_child_samples=150,
            reg_lambda=3,
            random_state=71,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(inputs(frame), frame[TARGET])
        models[loss] = model.booster_.model_to_string()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "models.json.gz").write_bytes(gzip.compress(json.dumps(models).encode(), mtime=0))


def predict(frame):
    models = json.loads(gzip.decompress((OUT / "models.json.gz").read_bytes()))
    for loss, model in models.items():
        booster = lgb.Booster(model_str=model)
        assert booster.feature_name() == FEATURES
        frame[loss] = booster.predict(inputs(frame), num_threads=2)


def assess(frame, weight):
    frame["unguarded"] = ((1 - weight) * frame.l1 + weight * frame.l2).clip(0, 100)
    frame["candidate"] = guard(frame.level, frame.incumbent, frame.unguarded)
    low = frame.level < 40
    assert frame.loc[low, "candidate"].equals(frame.loc[low, "incumbent"])
    names = ["naive", "incumbent", "unguarded", "candidate"]
    rows = []
    for (seed, week), part in frame.groupby(["seed", "week"]):
        scores = {k: metrics(part, k) for k in names}
        rows.append(dict(seed=int(seed), week=int(week), scores=scores))
    arms = {}
    for name in names:
        gates = []
        for row in rows:
            s = row["scores"]
            c, base = s[name], s["incumbent"]
            gates.append(
                dict(
                    bias=abs(c["bias"]) <= 3,
                    naive=c["mae"] < s["naive"]["mae"],
                    incumbent=c["mae"] < base["mae"],
                    low=c["low_count"] == 0 or c["low_mae"] <= base["low_mae"],
                )
            )
        arms[name] = dict(
            **metrics(frame, name),
            weeks=len(rows),
            bias_pass=sum(g["bias"] for g in gates),
            worst_bias=max(abs(r["scores"][name]["bias"]) for r in rows),
            beats_naive=sum(g["naive"] for g in gates),
            beats_incumbent=sum(g["incumbent"] for g in gates),
            low_pass=sum(g["low"] for g in gates),
            passes=sum(all(g.values()) for g in gates),
        )
    return dict(summary=arms, weekly=rows)


def hashes():
    root = source.ROOT
    files = [
        Path(__file__),
        Path(source.__file__),
        root / "scripts/study_level_ablation.py",
        root / "scripts/evaluate_crossing_risk_followup.py",
        root / "src/wlm/features/forecasting.py",
        root / "src/wlm/features/grid.py",
        root / "src/wlm/data/generator.py",
        root / "params.yaml",
        root / "config/tank.yaml",
        OUT / "models.json.gz",
        source.BUNDLE / "model.joblib",
        source.BUNDLE / "profile.json",
        source.BUNDLE / "feature_list.json",
    ]
    return {p.resolve().relative_to(root.resolve()).as_posix(): digest(p) for p in files}


def run(stage, cache):
    protocol = OUT / "protocol.json"
    if stage == "fit":
        train(read(stage, cache))
        return
    if stage != "calibration":
        frozen = json.loads(protocol.read_text())
        assert hashes() == frozen["hashes"] and frozen["features"] == FEATURES
    frame = read(stage, cache)
    predict(frame)
    if stage == "calibration":
        trials = [
            dict(weight=w, **assess(frame, w)["summary"]["candidate"])
            for w in [0.0, 0.25, 0.5, 0.75, 1.0]
        ]
        winner = min(trials, key=lambda t: (-t["bias_pass"], -t["passes"], t["mae"], t["weight"]))
        json_write(
            protocol,
            dict(
                stages=STAGES,
                features=FEATURES,
                hashes=hashes(),
                trials=trials,
                weight=winner["weight"],
                selection="Most weeks within bias limit, then all gates, "
                "then lowest MAE and lowest L2 weight. Incumbent through 40%, linear ramp to 50%.",
                advance="Every week in both later windows must meet absolute bias <=3 pp, "
                "beat naive and incumbent MAE, and preserve MAE when issue level <40%.",
            ),
        )
        print(winner)
        return
    result = assess(frame, frozen["weight"])
    data = frame[
        ["seed", "time", "week", "level", TARGET, "incumbent", "l1", "l2", "unguarded", "candidate"]
    ]
    path = OUT / f"{stage}.csv.gz"
    path.write_bytes(gzip.compress(data.to_csv(index=False, lineterminator="\n").encode(), mtime=0))
    result.update(protocol_hash=digest(protocol), origins_hash=digest(path))
    json_write(OUT / f"{stage}.json", result)
    print(stage, result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.stage, args.cache)
    run(args.stage, args.cache)
