"""Development-only, synthetic advance bookings with ordinary paired controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import study_draw_frequency as prior
from study_shift_deadlines import evaluate
from study_warning_history import HOUR, distinct_matches

windows = prior.windows
OUT = windows.ROOT / "reports/success/usage_notice"
STAGES = {
    "calibration": ("2041-01-01", 941000, 8),
    "evaluation": ("2041-04-01", 942000, 16),
    "replication": ("2041-07-01", 943000, 16),
}


def booking(date, i):
    # An exogenous input shared by both simulation paths, including cancellations.
    start = date + pd.Timedelta(days=9, hours=(0, 0, 4, 12)[i % 4])
    return dict(
        start=start.isoformat(),
        received=(start - 6 * HOUR).isoformat(),
        daily_liters=(3900, 4800, 4350, 4200)[(i // 4) % 4],
    )


def prepare_one(task):
    stage, i, cache = task
    stamp, first, _ = STAGES[stage]
    date = pd.Timestamp(stamp, tz="UTC")
    seed = first + i
    plan = booking(date, i)
    windows.json_write(cache / f"{seed}_notice.json", plan)
    start = pd.Timestamp(plan["start"])
    shifted, ordinary, divergence = windows.paired(seed, date, 15, start.hour)
    model = joblib.load(windows.MODEL_PATH)
    profile = windows.AnomalyBundle.load(windows.PROFILE_DIR).profile
    for name, raw in [("ordinary", ordinary), ("shift", shifted)]:
        frame, crossings = windows.inputs(raw, profile, model)
        frame.to_parquet(cache / f"{seed}_{name}.parquet", index=False)
        windows.json_write(
            cache / f"{seed}_{name}.json",
            dict(
                scenario=name,
                seed=seed,
                shift=start.isoformat(),
                divergence=divergence.isoformat(),
                crossings=[c.isoformat() for c in crossings],
            ),
        )
    return seed


def prepare(stage, cache):
    cache.mkdir(exist_ok=True, parents=True)
    tasks = [(stage, i, cache) for i in range(STAGES[stage][2])]
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(prepare_one, tasks)))


def risk_votes(history, plan):
    """Replay seven past profiles from issue state, scaling planned intervals only."""
    if not plan or history.empty:
        return 0
    now = history.time.iloc[-1]
    if now < pd.Timestamp(plan["received"]):
        return 0
    start = pd.Timestamp(plan["start"])
    if plan.get("cancelled") and pd.Timestamp(plan["cancelled"]) <= now:
        return 0
    if not history.eligible.iloc[-1] or not history.level.iloc[-1] > 15:
        return 0
    recent = history.iloc[-673:]
    if len(recent) != 673 or not recent.time.diff().dropna().eq(HOUR / 4).all():
        return 0
    meter = recent.meter.interpolate(limit=2, limit_area="inside")
    demand = meter.diff().iloc[1:].clip(lower=0).to_numpy().reshape(7, 96)
    volume = 1178.097 * float(history.level.iloc[-1]) / 100
    active = history.pump.iloc[-1] >= 0.5
    split = int((start - now) // (HOUR / 4))
    votes = 0
    for day in demand:
        if not np.isfinite(day).all() or day.sum() <= 0:
            continue
        v = volume
        on = active
        factor = plan["daily_liters"] / day.sum()
        for j, liters in enumerate(day):
            # Constant demand within each quarter-hour and nominal 3 L/min refill.
            rate = liters * (factor if j >= split else 1) / 15
            for _ in range(15):
                if v <= 1178.097 * 0.35:
                    on = True
                elif v >= 1178.097 * 0.90:
                    on = False
                v += (3 if on else 0) - rate
                if v <= 1178.097 * 0.15:
                    break
            if v <= 1178.097 * 0.15:
                votes += 1
                break
    return votes


def notice_signal(frame, plan):
    votes = pd.Series(0, index=frame.index)
    if plan:
        when = pd.Timestamp(plan["received"]).ceil("15min")
        before = frame.loc[frame.time.le(when)]
        if len(before) and before.time.iloc[-1] == when:
            votes.loc[before.index[-1]] = risk_votes(before, plan)
    return votes


def runs(stage, cache, limit):
    windows.STAGES[stage] = STAGES[stage]
    stamp, first, _ = STAGES[stage]
    for f, meta, start in prior.load(stage, cache):
        i = meta["seed"] - first
        plan = json.loads((cache / f"{first + i}_notice.json").read_text())
        assert plan == booking(pd.Timestamp(stamp, tz="UTC"), i)
        f["draw_score"] = prior.draw_score(f)
        frame, _, _ = next(prior.candidate([(f, meta, start)], limit))
        late = dict(plan, received=(pd.Timestamp(plan["start"]) + HOUR).isoformat())
        cancelled = dict(plan, cancelled=plan["received"])
        frame["early"] = notice_signal(frame, plan)
        frame["late"] = notice_signal(frame, late)
        frame["none"] = notice_signal(frame, None)
        frame["cancelled"] = notice_signal(frame, cancelled)
        # Rotate by block to avoid always missing a particular time of day.
        mode = (i + i // 4) % 4
        frame["mixed"] = frame[
            ("early", "early", "late", "none")[mode]
            if meta["scenario"] == "shift"
            else ("early", "cancelled", "none", "none")[mode]
        ]
        yield frame, meta, start, plan


def compare(dataset, key, minimum):
    results = []
    for f, meta, start, plan in dataset:
        extra = f[key].ge(minimum)
        row = evaluate(f.assign(score=(f.score.ge(1) | extra).astype(float)), meta, start, None)
        row.update(
            plan=plan,
            extra_votes=int(f[key].max()),
            trigger_times=[t.isoformat() for t in f.time[extra]],
        )
        results.append(row)
    controls = [r for r in results if r["scenario"] == "ordinary"]
    shifts = [r for r in results if r["scenario"] == "shift"]
    events = [m for r in shifts for m in r["matches"]]
    first = [r["matches"][0] for r in shifts if r["matches"]]
    distinct = 0
    for r in shifts:
        alerts = [dict(time=pd.Timestamp(t)) for t in r["alerts"]]
        crossings = [pd.Timestamp(m["crossing_time"]) for m in r["matches"]]
        distinct += len(distinct_matches(alerts, crossings))
    false = sum(r["false_episodes"] for r in controls)
    return dict(
        summary=dict(
            crossings=len(events),
            timely=sum(m["meets_6h"] for m in events),
            distinct=distinct,
            first=len(first),
            first_timely=sum(m["meets_6h"] for m in first),
            first_6_24h=sum(
                any(
                    6 * HOUR
                    <= pd.Timestamp(r["matches"][0]["crossing_time"]) - pd.Timestamp(t)
                    <= 24 * HOUR
                    for t in r["alerts"]
                )
                for r in shifts
                if r["matches"]
            ),
            ordinary_days=6 * len(controls),
            false=false,
            weekly=false * 7 / (6 * len(controls)),
            ordinary_crossings=sum(len(r["matches"]) for r in controls),
        ),
        runs=results,
    )


def run(stage, cache, generate):
    from study_level_ablation import digest

    path = OUT / "protocol.json"
    old = prior.OUT / "protocol.json"
    ref = json.loads(old.read_text())
    assert ref["hashes"] == prior.fingerprint()
    hashes = dict(script=digest(Path(__file__)), previous=digest(old))
    if stage != "calibration":
        frozen = json.loads(path.read_text())
        assert frozen["hashes"] == hashes
        minimum = frozen["minimum"]
    if generate:
        prepare(stage, cache)
    dataset = list(runs(stage, cache, ref["limit"]))
    if stage == "calibration":
        trials = [dict(minimum=k, **compare(dataset, "mixed", k)["summary"]) for k in range(1, 8)]
        valid = [t for t in trials if t["weekly"] <= 1]
        if not valid:
            raise ValueError("No feasible threshold on mixed controls")
        minimum = max(
            valid,
            key=lambda r: (r["first_6_24h"], r["timely"], r["distinct"], -r["false"], r["minimum"]),
        )["minimum"]
        windows.json_write(
            path,
            dict(
                stages=STAGES,
                hashes=hashes,
                minimum=minimum,
                trials=trials,
                selection="Mixed <=1/week, maximize first 6-24h, timely, distinct, then fewer "
                "false and higher vote count.",
                gate="Every crossing timely and <=1 false episode/week in each mixed window. "
                "Report early, late, missing and unreported cancellation sensitivity separately.",
            ),
        )
    results = {
        key: compare(dataset, key, minimum)
        for key in ("none", "early", "late", "mixed", "cancelled")
    }
    assert results["none"] == results["cancelled"]
    windows.json_write(OUT / f"{stage}.json", dict(protocol=digest(path), results=results))
    print(stage, minimum, results["mixed"]["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.cache, args.prepare)
