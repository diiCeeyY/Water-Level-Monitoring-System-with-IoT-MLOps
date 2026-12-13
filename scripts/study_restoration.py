"""Offline delay and repair-notice comparison with a hypothetical supply switch."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import study_demand_twins as twins
from evaluate_crossing_risk_followup import FORECAST_CACHE
from study_demand_twins import H, ref
from study_supply_indicator import trigger

OUT = twins.OUT / "restoration"
# Nominal job length is assigned before actual duration is sampled by the simulator.
JOBS = {"short": (2, 1, 4), "medium": (12, 6, 18), "long": (36, 28, 52)}
STAGES = {"calibration": ("2046-01-01", 991000, 4), "evaluation": ("2046-07-01", 992000, 8)}
WAITS = (1, 2, 4, 6)
FEEDS = ("notice", "delayed", "low", "high", "absent")


def gate(down, wait, advertised, latency):
    """Only the live switch history and a notice available at this tick enter the gate."""
    elapsed = (down.groupby((~down).cumsum()).cumsum() - 1) / 4
    # A long announced interruption can bypass the wait. Never postpone beyond the wait.
    notice = elapsed.ge(latency) & (advertised - elapsed).ge(6)
    return down & (elapsed.ge(wait) | notice)


def evaluate(alerts, onset, targets, crossings):
    times = sorted(a["time"] for a in alerts)
    leads = [
        max(
            ((t - x).total_seconds() / 60 for x in times if max(onset, t - 48 * H) <= x <= t),
            default=None,
        )
        for t in targets
    ]
    return dict(
        times=[x.isoformat() for x in times],
        leads=leads,
        false=ref.alert_metrics(alerts, crossings)[1],
    )


def run(task):
    date, seed, job, factor, frozen = task
    start = pd.Timestamp(date, tz="UTC")
    nominal, lo, hi = JOBS[job]
    params = ref.generation_params(seed, 15, [9, 4, 2], daily_consumption_multiplier=factor)
    params["start_time"] = start.isoformat()
    params["event_catalogue"] = {
        "supply_outage": dict(
            event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[lo, hi]
        )
    }
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    raw, events = ref.generate_dataset(params, tank)
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    onset = pd.Timestamp(events.start_time.iloc[0])
    end = pd.Timestamp(events.end_time.iloc[0])
    # Perfect switch is a hypothetical additional measurement, absent from real telemetry.
    grid = ref.resample_to_grid(raw)
    down = grid.time.ge(onset) & grid.time.lt(end)
    models = ref.load_forecasters()
    base = twins.signals(raw, start, models, [0])["0"]
    _, diag = ref.build_issue_features(raw, profile=models[0].profile)
    safe = grid.valid_frac.ge(0.8) & ~diag.str.startswith("sensor_")
    risk = trigger(down, grid.volume_l - 0.15 * tank.capacity_l, twins.project(grid, 24))
    scored = grid.time.ge(start + 168 * H) & grid.time.lt(start + 312 * H)
    assert scored.sum() == 576
    signals = {"immediate": risk}
    for w in WAITS if frozen is None else [frozen["wait"]]:
        signals[f"wait{w}"] = risk & gate(down, w, 0, 0)
    for w in WAITS if frozen is None else [frozen["notice"]]:
        adverts = {"notice": (nominal, 0.5)}
        if frozen is not None:
            adverts.update(delayed=(nominal, 4), low=(2, 0.5), high=(36, 0.5), absent=(0, 0))
        for name, (estimate, delay) in adverts.items():
            signals[f"{name}{w}"] = risk & gate(down, w, estimate, delay)
    crossings = ref.find_critical_crossings(raw)
    targets = [t for t in crossings if onset <= t < end]
    row = dict(
        seed=seed,
        job=job,
        multiplier=factor,
        onset=onset.isoformat(),
        end=end.isoformat(),
        crossings=[t.isoformat() for t in crossings],
        targets=[t.isoformat() for t in targets],
        policies={"base": evaluate(base, onset, targets, crossings)},
    )
    for key, flag in signals.items():
        added = ref.candidate_alerts(
            times=grid.time[scored],
            levels=grid.level[scored].to_numpy(),
            eligible=safe[scored].to_numpy(),
            scores=flag[scored].to_numpy(dtype=float),
            threshold=1.0,
        )
        assert all(onset <= a["time"] < end for a in added)
        result = evaluate(base + added, onset, targets, crossings)
        result["extra"] = [a["time"].isoformat() for a in added]
        row["policies"][key] = result
    return row


def stats(rows, key):
    items = [r["policies"][key] for r in rows]
    leads = [x for i in items for x in i["leads"]]
    false = sum(i["false"] for i in items)
    return dict(
        timely=sum((x or 0) >= 360 for x in leads),
        crossings=len(leads),
        missed=leads.count(None),
        false=false,
        per_week=false * 7 / (6 * len(rows)),
    )


def choose(rows, mode):
    ordinary = [r for r in rows if r["multiplier"] == 1]
    candidates = {}
    for w in WAITS:
        key = f"{mode}{w}"
        s = stats(rows, key)
        if stats(ordinary, key)["per_week"] <= 1:
            candidates[w] = (-s["timely"], s["false"], w)
    if not candidates:
        raise ValueError("No schedule met ordinary calibration budget")
    return min(candidates, key=candidates.get)


def hashes():
    paths = [
        Path(__file__),
        Path(twins.__file__),
        Path(ref.__file__),
        ref.ROOT / "scripts/study_supply_indicator.py",
        ref.ROOT / "scripts/evaluate_crossing_risk_followup.py",
        ref.ROOT / "params.yaml",
        ref.ROOT / "config/tank.yaml",
        ref.ROOT / "src/wlm/data/generator.py",
        ref.ROOT / "src/wlm/data/scenarios.py",
    ]
    for tag in ("wlm-forecast-6h", "wlm-forecast-24h"):
        paths.extend(
            FORECAST_CACHE / tag / name
            for name in ["model.joblib", "profile.json", "feature_list.json"]
        )
    return {p.relative_to(ref.ROOT).as_posix(): ref.digest(p) for p in paths}


def main():
    frozen = None
    with ProcessPoolExecutor(max_workers=4) as pool:
        for stage, (date, first, n) in STAGES.items():
            tasks = [
                (date, first + i + n * (j + 3 * k), job, factor, frozen)
                for k, factor in enumerate([1, 2.5])
                for j, job in enumerate(JOBS)
                for i in range(n)
            ]
            rows = list(pool.map(run, tasks))
            if stage == "calibration":
                frozen = {m: choose(rows, m) for m in ["wait", "notice"]}
                ref.json_write(
                    OUT / "freeze.json",
                    dict(waits=frozen, hashes=hashes(), stages=STAGES, jobs=JOBS),
                )
            assert json.loads((OUT / "freeze.json").read_text())["waits"] == frozen
            groups = {
                "all": rows,
                "ordinary": [r for r in rows if r["multiplier"] == 1],
                "heavy": [r for r in rows if r["multiplier"] == 2.5],
            }
            groups.update({j: [r for r in rows if r["job"] == j] for j in JOBS})
            summary = {
                g: {key: stats(group, key) for key in rows[0]["policies"]}
                for g, group in groups.items()
            }
            ref.json_write(OUT / f"{stage}.json", dict(summary=summary, runs=rows))
            print(stage, frozen, summary["all"], flush=True)


if __name__ == "__main__":
    main()
