"""Retrospective diagnostics only. Never use future water balance as model input."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from study_calendar_level import OUT, TARGET, digest, hashes, json_write, source

from wlm.data.generator import generate_dataset_with_water_balance


def reconstruct(args):
    seed, stamp, cache = args
    tank = source.load_tank_config(source.ROOT / "config/tank.yaml")
    params = source.generation_params(seed, 30, [7, 21, 2])
    params["start_time"] = pd.Timestamp(stamp, tz="UTC").isoformat()
    raw, events, balance = generate_dataset_with_water_balance(params, tank)
    assert events.empty and balance.leak_l.eq(0).all()
    grid = source.resample_to_grid(raw).set_index("time")
    b = balance.set_index("time")
    b.index = pd.to_datetime(b.index, utc=True)
    assert b.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=1)).all()
    np.testing.assert_allclose(
        b.volume_before_l + b.pump_inflow_l - b.consumption_l + b.clipping_adjustment_l,
        b.volume_after_l,
    )
    # Generator observes level first and then applies flows during that minute.
    totals = horizon_flows(b)
    grid[["pump_l", "demand_l"]] = totals.reindex(grid.index)
    grid["actual"] = grid.level.shift(-96)
    grid[["level", "actual", "pump_l", "demand_l"]].to_parquet(cache / f"{seed}.parquet")
    return seed


def horizon_flows(b):
    flows = b[["pump_inflow_l", "consumption_l"]]
    return flows.rolling(1440).sum().shift(-1439)


def prepare(cache):
    cache.mkdir(exist_ok=True, parents=True)
    stages = json.loads((OUT / "protocol.json").read_text())["stages"]
    tasks = []
    for name in ("evaluation", "replication"):
        stamp, first, n = stages[name]
        tasks.extend((seed, stamp, cache) for seed in range(first, first + n))
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(reconstruct, tasks)))


def load(stage, cache):
    results = json.loads((OUT / f"{stage}.json").read_text())
    path = OUT / f"{stage}.csv.gz"
    assert results["origins_hash"] == digest(path)
    assert results["protocol_hash"] == digest(OUT / "protocol.json")
    f = pd.read_csv(path, parse_dates=["time"])
    assert not f.duplicated(["time", "seed"]).any()
    grouped = []
    for seed, g in f.groupby("seed"):
        grid = pd.read_parquet(cache / f"{seed}.parquet").reindex(g.time)
        assert grid.notna().all().all()
        for col, ref in [("level", "level"), (TARGET, "actual")]:
            np.testing.assert_allclose(g[col], grid[ref], atol=1e-10, rtol=0)
        grouped.append(g.assign(pump=grid.pump_l.to_numpy(), demand=grid.demand_l.to_numpy()))
    f = pd.concat(grouped)
    f["error"] = f.candidate - f[TARGET]
    f["adjustment"] = f.candidate - f.unguarded
    f["bias"] = f.groupby(["seed", "week"]).error.transform("mean")
    f["status"] = np.select([f.bias > 3, f.bias < -3], ["high", "low"], default="pass")
    f["stage"] = stage
    f["band"] = np.select([f.level < 40, f.level < 50], ["below40", "40to50"], default="50plus")
    for row in results["weekly"]:
        g = f[(f.seed == row["seed"]) & (f.week == row["week"])]
        assert len(g) == 672
        for col in ["candidate", "unguarded", "incumbent"]:
            np.testing.assert_allclose(
                (g[col] - g[TARGET]).mean(), row["scores"][col]["bias"], atol=1e-10
            )
    return f


def breakdown(f, group):
    rows = {}
    for name, g in f.groupby(group):
        rows[str(name)] = dict(
            n=len(g),
            bias=float(g.error.mean()),
            contribution=float(g.error.sum() / len(f)),
            adjustment=float(g.adjustment.sum() / len(f)),
        )
    np.testing.assert_allclose(
        sum(row["contribution"] for row in rows.values()), f.error.mean(), atol=1e-10
    )
    np.testing.assert_allclose(
        sum(row["adjustment"] for row in rows.values()), f.adjustment.mean(), atol=1e-10
    )
    return rows


def describe(f):
    return dict(
        n=len(f),
        weeks=len(f) // 672,
        bias=float(f.error.mean()),
        raw_bias=float((f.unguarded - f[TARGET]).mean()),
        incumbent_bias=float((f.incumbent - f[TARGET]).mean()),
        predicted=float(f.candidate.mean()),
        actual=float(f[TARGET].mean()),
        demand_l=float(f.demand.mean()),
        pump_l=float(f.pump.mean()),
        by_flow=breakdown(f, np.where(f.pump > 0, "pumped", "no_pump")),
        by_level=breakdown(f, f.band),
        bands=level_bands(f),
    )


def level_bands(f):
    labels = pd.cut(
        f.level,
        [0, 40, 50, 60, 70, 80, 101],
        right=False,
        labels=["below40", "40-50", "50-60", "60-70", "70-80", "80plus"],
    )
    assert labels.notna().all()
    rows = {}
    for label, g in f.groupby(labels, observed=True):
        rows[str(label)] = dict(
            n=len(g),
            bias=float(g.error.mean()),
            contribution=float(g.error.sum() / len(f)),
            pump_share=float(g.pump.gt(0).mean()),
            by_flow=breakdown(g, np.where(g.pump > 0, "pumped", "no_pump")),
        )
    np.testing.assert_allclose(
        sum(v["contribution"] for v in rows.values()), f.error.mean(), atol=1e-10
    )
    return rows


def run(cache):
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert hashes() == protocol["hashes"]
    f = pd.concat(
        [load(stage, cache) for stage in ("evaluation", "replication")], ignore_index=True
    )
    weekly = []
    for (seed, week), g in f.groupby(["seed", "week"]):
        weekly.append(
            dict(
                seed=int(seed),
                week=int(week),
                stage=g.stage.iloc[0],
                status=g.status.iloc[0],
                **describe(g),
            )
        )
    summaries = {key: describe(g) for key, g in f.groupby("status")}
    report = dict(
        source_protocol=digest(OUT / "protocol.json"),
        script=digest(Path(__file__)),
        summaries=summaries,
        stage_bands={
            stage: {key: level_bands(q) for key, q in g.groupby("status")}
            for stage, g in f.groupby("stage")
        },
        weekly=weekly,
    )
    json_write(OUT / "bias_audit.json", report)
    print(
        pd.DataFrame(weekly)
        .drop(columns=["bands", "by_flow", "by_level", "stage", "weeks", "n"])
        .query("status != 'pass'")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.cache)
    run(args.cache)
