"""Reproduce the July development deadlines and build paired synthetic windows."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import joblib
import pandas as pd
from study_warning_history import (
    FEATURES,
    HOUR,
    MODEL_PATH,
    OUT,
    PROFILE_DIR,
    ROOT,
    THRESHOLD,
    AnomalyBundle,
    build_issue_features,
    evaluate_run,
    find_critical_crossings,
    generation_params,
    hashes,
    history_votes,
    json_write,
    load_tank_config,
    quality_mask,
)

from wlm.data.generator import generate_dataset_with_water_balance as simulate

DEST = ROOT / "reports/success/shift_deadlines"
STAGES = {
    "trace": ("2029-07-01", 823000, 4),
    "calibrate": ("2030-01-01", 831000, 8),
    "evaluate": ("2030-04-01", 832000, 12),
}


def paired(seed, date, days, hour):
    tank = replace(load_tank_config(ROOT / "config/tank.yaml"), nominal_flow_lpm=3)
    cfg = generation_params(seed, days, [9, days - 11, 2])
    cfg["start_time"] = date.isoformat()
    ordinary, _, normal = simulate(cfg, tank)
    _, _, heavy = simulate(dict(cfg, daily_consumption_multiplier=10), tank)
    demand = normal.consumption_l.to_numpy().copy()
    split = 9 * 1440 + hour * 60
    demand[split:] = heavy.consumption_l.to_numpy()[split:]
    raw, _, balance = simulate(cfg, tank, consumption_override=demand)
    assert (balance.consumption_l.to_numpy() == demand).all()
    for table in (raw, ordinary):
        table["ts"] = pd.to_datetime(table.ts, utc=True)
    assert raw.ts.equals(ordinary.ts)
    delta = raw.level_pct.ne(ordinary.level_pct)
    divergence = raw.ts[delta].iloc[0]
    assert divergence > date + pd.Timedelta(minutes=split)
    return raw, ordinary, divergence


def inputs(raw, profile, model):
    f, diag = build_issue_features(raw, profile=profile)
    frame = pd.DataFrame(
        dict(
            time=f.time,
            level=f.level,
            eligible=quality_mask(f, diag),
            score=model.predict_proba(f[FEATURES])[:, 1],
            pump=f.pump_frac_now,
        )
    )
    # Smooth volume over the latest five minutes. Integrate pump commands over
    # the same timestamps. This estimate assumes the configured 3 L/min pump.
    x = raw.set_index("ts").asfreq("min")
    commands = x.pump_on.astype(float).shift().fillna(0).cumsum()
    adjusted = (commands * 3 - x.volume_l.where(x.sensor_ok)).rolling(5, min_periods=4).median()
    frame["meter"] = adjusted.reindex(frame.time).to_numpy()
    frame["duty"] = frame.pump.rolling(96, min_periods=90).mean()
    crossings = find_critical_crossings(raw)
    frame["votes"] = history_votes(frame.time, crossings, 12)
    return frame, crossings


def trace(frame, raw, normal, meta, start, expected, choice):
    run = evaluate_run(frame, meta, start, choice)
    assert run["matches"] == expected["matches"] and run["decisions"] == expected["decisions"]
    details = []
    for i, m in enumerate(run["matches"]):
        if i and m["meets_6h"]:
            continue
        crossing = pd.Timestamp(m["crossing_time"])
        deadline = crossing - 6 * HOUR
        last = frame[frame.time <= deadline].iloc[-1]
        mask = raw.ts.gt(start) & raw.ts.le(last.time)

        def drop(table):
            part = table.loc[mask]
            return round(
                float(
                    part.volume_l.iloc[0]
                    - part.volume_l.iloc[-1]
                    + 3 * part.pump_on.iloc[:-1].sum()
                ),
                2,
            )

        details.append(
            dict(
                **m,
                first=i == 0,
                deadline=deadline.isoformat(),
                last_issue=last.time.isoformat(),
                first_difference=meta["divergence"],
                level_pct=float(last.level),
                eligible=bool(last.eligible),
                v2_score=float(last.score),
                threshold=THRESHOLD,
                duty=float(last.duty),
                votes=int(last.votes),
                estimated_draw_l=drop(raw),
                ordinary_draw_l=drop(normal),
                latest_hour_draw_l=float(frame.set_index("time").meter.diff(4).loc[last.time]),
                before_shift=pd.Timestamp(m["first_alert_time"]) < start,
            )
        )
    return details


def prepare(stage, cache, indices):
    frozen = json.loads((OUT / "protocol.json").read_text())
    assert hashes() == frozen["hashes"] and frozen["choice"] == {"hours": 12, "days": 2}
    model = joblib.load(MODEL_PATH)
    profile = AnomalyBundle.load(PROFILE_DIR).profile
    cache.mkdir(parents=True, exist_ok=True)
    stamp, first, n = STAGES[stage]
    date = pd.Timestamp(stamp, tz="UTC")
    day9 = date + 9 * 24 * HOUR
    details = {}
    for i in indices:
        assert 0 <= i < n
        seed = first + i
        hour = 0 if stage == "trace" else [0, 0, 4, 12][i % 4]
        raw, normal, diff = paired(seed, date, 39 if stage == "trace" else 15, hour)
        for name, table in [("shift", raw), ("ordinary", normal)]:
            frame, crossings = inputs(table, profile, model)
            meta = dict(
                seed=seed,
                scenario=name,
                divergence=diff.isoformat(),
                shift=(day9 + hour * HOUR).isoformat(),
                crossings=[t.isoformat() for t in crossings],
            )
            if stage == "trace":
                source = json.loads((OUT / "shift.json").read_text())
                expected = next(
                    r for r in source["runs"] if r["path"] == "combined" and r["seed"] == seed
                )
                details[str(seed)] = trace(
                    frame, raw, normal, meta, day9, expected, frozen["choice"]
                )
                json_write(DEST / "trace.json", details)
                break
            frame.to_parquet(cache / f"{seed}_{name}.parquet", index=False)
            json_write(cache / f"{seed}_{name}.json", meta)
        print(seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.stage, args.cache, range(STAGES[args.stage][2]))
