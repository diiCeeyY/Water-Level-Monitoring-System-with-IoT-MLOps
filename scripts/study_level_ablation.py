"""Development-only comparison of 24h LightGBM models with and without level."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from evaluate_crossing_risk_followup import json_write
from prepare_level_study import BUNDLE, OUT, ROOT, STAGES, load_bundle

from wlm.models.baselines import PersistenceBaseline, SeasonalNaiveBaseline

TARGET = "target_level_24h"
OUTPUTS = ["incumbent", "naive", "refit", "level_added"]


def digest(path):
    content = path.read_bytes()
    if path.suffix not in {".gz", ".joblib"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def fingerprints():
    paths = [
        Path(__file__),
        ROOT / "scripts/prepare_level_study.py",
        ROOT / "scripts/evaluate_crossing_risk_followup.py",
        ROOT / "src/wlm/features/forecasting.py",
        ROOT / "src/wlm/features/grid.py",
        ROOT / "src/wlm/data/generator.py",
        ROOT / "params.yaml",
        ROOT / "config/tank.yaml",
        BUNDLE / "model.joblib",
        BUNDLE / "feature_list.json",
        BUNDLE / "metadata.json",
        BUNDLE / "profile.json",
        OUT / "models.json.gz",
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def read(stage, cache):
    stamp, first, n = STAGES[stage]
    start = pd.Timestamp(stamp, tz="UTC") + pd.Timedelta(days=7)
    pieces = []
    for seed in range(first, first + n):
        f = pd.read_parquet(cache / f"{seed}.parquet")
        assert f.seed.eq(seed).all() and f.time.is_unique
        assert f.time.ge(start).all() and f.time.lt(start + pd.Timedelta(days=21)).all()
        assert set(f.week) == {1, 2, 3}
        pieces.append(f)
    frame = pd.concat(pieces, ignore_index=True)
    frame["naive"] = PersistenceBaseline().predict(frame)
    np.testing.assert_array_equal(frame.naive, SeasonalNaiveBaseline(horizon_h=24).predict(frame))
    return frame


def metrics(f, name):
    err = f[name].to_numpy() - f[TARGET].to_numpy()
    assert np.isfinite(err).all()
    low = f.level.to_numpy() < 40
    return dict(
        n=len(err),
        mae=float(np.abs(err).mean()),
        bias=float(err.mean()),
        low_count=int(low.sum()),
        low_mae=float(np.abs(err[low]).mean()) if low.any() else None,
    )


def gates(stats):
    c = stats["level_added"]
    base = stats["incumbent"]
    return dict(
        bias=abs(c["bias"]) <= 3,
        naive=c["mae"] < stats["naive"]["mae"],
        incumbent=c["mae"] < base["mae"],
        low=c["low_count"] == 0 or c["low_mae"] <= base["low_mae"],
    )


def summarize(frame):
    rows = []
    for (seed, week), f in frame.groupby(["seed", "week"]):
        stats = {k: metrics(f, k) for k in OUTPUTS}
        rows.append(dict(seed=int(seed), week=int(week), metrics=stats, gates=gates(stats)))
    return dict(
        pooled={k: metrics(frame, k) for k in OUTPUTS},
        weekly_bias_passes={
            k: sum(abs(r["metrics"][k]["bias"]) <= 3 for r in rows) for k in OUTPUTS
        },
        weekly_gate_passes={k: sum(r["gates"][k] for r in rows) for k in rows[0]["gates"]},
        all_gates=sum(all(r["gates"].values()) for r in rows),
        weekly=rows,
    )


def train(f, leaves):
    columns = load_bundle().feature_cols
    assert "level" not in columns and not any(c.startswith("target_") for c in columns)
    trained = {}
    for name, cols in [("refit", columns), ("level_added", [*columns, "level"])]:
        trained[name] = {}
        for loss in ["l1", "l2"]:
            model = lgb.LGBMRegressor(
                objective="regression_" + loss,
                n_estimators=110,
                num_leaves=leaves,
                learning_rate=0.05,
                min_child_samples=100,
                reg_lambda=3.0,
                verbosity=-1,
                n_jobs=2,
                deterministic=True,
                force_col_wise=True,
                random_state=71,
            )
            model.fit(f[cols], f[TARGET])
            trained[name][loss] = model.booster_.model_to_string()
    return trained


def components(frame, models):
    for name, losses in models.items():
        for loss, text in losses.items():
            booster = lgb.Booster(model_str=text)
            frame[name + "_" + loss] = booster.predict(frame[booster.feature_name()], num_threads=2)


def combine(frame, weight):
    for name in ["refit", "level_added"]:
        frame[name] = ((1 - weight) * frame[name + "_l1"] + weight * frame[name + "_l2"]).clip(
            0, 100
        )


def select(cache):
    fit = read("fit", cache)
    selection = read("selection", cache)
    assert fit.time.max() + pd.Timedelta(hours=24) < selection.time.min()
    trials = []
    saved = {}
    for leaves in [7, 15, 31]:
        models = train(fit, leaves)
        saved[leaves] = models
        components(selection, models)
        combine(selection, 0.5)
        trials.append(dict(leaves=leaves, results=summarize(selection)))
    # Equal weighting avoids selecting capacity to favor either feature set.
    winner = min(
        trials,
        key=lambda t: sum(t["results"]["pooled"][m]["mae"] for m in ["refit", "level_added"]),
    )
    leaves = winner["leaves"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models.json.gz").write_bytes(gzip.compress(json.dumps(saved[leaves]).encode(), mtime=0))
    json_write(
        OUT / "selection.json",
        dict(rows=len(fit), leaves=leaves, trials=trials, hashes=fingerprints()),
    )
    print("selected leaves", leaves)


def calibrate(frame):
    trials = []
    for weight in [0.0, 0.25, 0.5, 0.75, 1.0]:
        combine(frame, weight)
        trials.append(dict(weight=weight, results=summarize(frame)))
    # Prioritize weekly bias compliance, then minimize MAE on calibration only.
    winner = min(
        trials,
        key=lambda t: (
            -t["results"]["weekly_bias_passes"]["level_added"],
            t["results"]["pooled"]["level_added"]["mae"],
            t["weight"],
        ),
    )
    protocol = dict(
        weight=winner["weight"],
        trials=trials,
        stages=STAGES,
        hashes=fingerprints(),
        advance="Every weekly fold must satisfy absolute bias <=3 pp, MAE strictly lower "
        "than incumbent and naive, and low-level MAE no worse than incumbent when observed.",
        low_definition="issue-time grid level below 40 percent",
        selection="Minimum sum of pooled refit and level-added MAE at equal loss weights.",
        calibration="Maximize weekly bias passes for level-added, then minimize its pooled MAE, "
        "then prefer smaller L2 weight. Apply same setting to the paired refit.",
    )
    json_write(OUT / "protocol.json", protocol)
    print("calibrated L2 weight", winner["weight"])


def run(stage, cache):
    if stage == "selection":
        select(cache)
        return
    previous = "selection" if stage == "calibration" else "protocol"
    frozen = json.loads((OUT / f"{previous}.json").read_text())
    if frozen["hashes"] != fingerprints():
        raise ValueError("experiment inputs changed")
    frame = read(stage, cache)
    models = json.loads(gzip.decompress((OUT / "models.json.gz").read_bytes()))
    components(frame, models)
    if stage == "calibration":
        calibrate(frame)
        return
    combine(frame, frozen["weight"])
    report = summarize(frame)
    report["advance"] = report["all_gates"] == len(report["weekly"])
    report["protocol_hash"] = digest(OUT / "protocol.json")
    per_origin = frame[["seed", "week", "time", "level", TARGET, *OUTPUTS]]
    payload = per_origin.to_csv(index=False, lineterminator="\n").encode()
    (OUT / "origins.csv.gz").write_bytes(gzip.compress(payload, mtime=0))
    report["origins_hash"] = digest(OUT / "origins.csv.gz")
    json_write(OUT / "evaluation.json", report)
    print({k: v for k, v in report.items() if k != "weekly"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["selection", "calibration", "evaluation"])
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.cache)
