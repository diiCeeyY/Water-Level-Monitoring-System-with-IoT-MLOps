"""Offline demand projection with matched counterfactual healthy pump controls."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import check_outage_fallback as ref
import numpy as np
import pandas as pd
from evaluate_crossing_risk_followup import FORECAST_CACHE

from wlm.data import generator

OUT = ref.OUT / "demand_twins"
H = ref.H
STAGES = {
    "calibration": ("2044-01-01", 971000, 8, 1.0),
    "evaluation": ("2044-04-01", 972000, 16, 1.0),
    "heavy": ("2044-07-01", 973000, 16, 2.5),
}
OPTIONS = [0, 8, 12, 16, 24]


def project(grid, hours):
    """Mean same-time net withdrawals over seven completed historical windows."""
    assert grid.time.diff().dropna().eq(H / 4).all()
    assert 0 < hours <= 24
    valid = grid.valid_frac.ge(0.8) & grid.pump_frac.eq(0)
    drop = -grid.volume_l.diff().where(valid & valid.shift(fill_value=False))
    steps = hours * 4
    # Leave pump-contaminated intervals out, retaining signed noise to avoid rectification bias.
    window = drop.rolling(steps, min_periods=int(np.ceil(0.75 * steps))).mean() * steps
    past = pd.concat([window.shift(96 * day - steps) for day in range(1, 8)], axis=1)
    return past.mean(axis=1).where(past.count(axis=1) >= 4).clip(lower=0)


def twins(params):
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    simulate = generator.generate_dataset_with_water_balance
    outage, events, a = simulate(params, tank)
    allocate = generator.allocate_events

    def healthy(**kwargs):
        # Advance RNG exactly as in the outage arm, then drop only the outage.
        events = allocate(**kwargs)
        assert len(events) == 1
        return []

    with patch.object(generator, "allocate_events", healthy):
        control, _, b = simulate(params, tank)
    cols = ["consumption_l", "sensor_noise_cm"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    pd.testing.assert_frame_equal(outage[["seq", "ts", "rssi"]], control[["seq", "ts", "rssi"]])
    for frame in (outage, control):
        frame["ts"] = pd.to_datetime(frame.ts, utc=True)
    diff = a.pump_inflow_l.ne(b.pump_inflow_l)
    change = pd.Timestamp(a.time[diff].iloc[0]) if diff.any() else None
    if change is not None:
        pd.testing.assert_frame_equal(outage[outage.ts <= change], control[control.ts <= change])
    return outage, control, events.iloc[0], change


def signals(raw, start, models, options):
    six, day, _ = models
    f, diag = ref.build_issue_features(raw, profile=six.profile)
    grid = ref.resample_to_grid(raw)
    assert grid.time.equals(f.time)
    f["safe"] = grid.valid_frac.ge(0.8) & ~diag.str.startswith("sensor_")
    f["dry"] = diag.eq("pump_no_flow").rolling(2).sum().eq(2)
    f["volume"] = grid.volume_l
    reserve = grid.volume_l - 0.15 * ref.load_tank_config(ref.ROOT / "config/tank.yaml").capacity_l
    for h in set(options + [24]) - {0}:
        f[f"risk{h}"] = project(grid, h).ge(reserve) & reserve.gt(0)
    f = f.loc[f.time.ge(start + 168 * H) & f.time.lt(start + 312 * H)].copy()
    assert len(f) == 576
    f["six"] = six.predict(f)
    f["day"] = day.predict(f)
    eta = [ref.compute_a3_forecast_crossing(r.level, r.six, r.day) for r in f.itertuples()]
    point = pd.Series([v is not None and 0 < v <= 24 for v in eta], index=f.index)
    missing = pd.Series([v is None for v in eta], index=f.index)
    fallback = missing & f.dry
    conditional = point.copy()
    for r in f.loc[fallback].itertuples():
        conditional.at[r.Index] = (
            0 < ref.compute_a2_profile_based(r.volume, r.time, six.profile) <= 24
        )
    dry = conditional | (fallback & f.risk24)
    flags = {"point": point, "conditional": conditional, "0": dry}
    for h in options:
        if h:
            flags[str(h)] = dry | (missing & ~f.dry & f[f"risk{h}"])
    return {
        key: ref.candidate_alerts(
            times=f.time,
            levels=f.level.to_numpy(),
            eligible=f.safe.to_numpy(),
            scores=flag.to_numpy(dtype=float),
            threshold=1.0,
        )
        for key, flag in flags.items()
    }


def run_pair(task):
    stamp, seed, mult, options = task
    start = pd.Timestamp(stamp, tz="UTC")
    params = ref.generation_params(seed, 15, [9, 4, 2], daily_consumption_multiplier=mult)
    params["start_time"] = start.isoformat()
    params["event_catalogue"] = {
        "supply_outage": dict(
            event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[50, 50]
        )
    }
    outage, control, event, change = twins(params)
    onset, end = pd.Timestamp(event.start_time), pd.Timestamp(event.end_time)
    models = ref.load_forecasters()
    assert not ref.find_critical_crossings(control)
    crossings = ref.find_critical_crossings(outage)
    targets = [t for t in crossings if onset <= t < end]
    a, b = [signals(raw, start, models, options) for raw in (outage, control)]
    row = dict(
        seed=seed,
        onset=onset.isoformat(),
        first_inflow_difference=change.isoformat() if change else None,
        targets=[t.isoformat() for t in targets],
        policies={},
    )
    for key, alerts in a.items():
        times = [x["time"] for x in alerts]
        healthy = [x["time"] for x in b[key]]
        if change is not None:
            assert [t for t in times if t <= change] == [t for t in healthy if t <= change]
        leads = [
            max(
                ((t - x).total_seconds() / 60 for x in times if max(onset, t - 48 * H) <= x <= t),
                default=None,
            )
            for t in targets
        ]
        row["policies"][key] = dict(
            outage=[t.isoformat() for t in times],
            healthy=[t.isoformat() for t in healthy],
            leads=leads,
            false=ref.alert_metrics(b[key], [])[1],
            outage_false=ref.alert_metrics(alerts, crossings)[1],
        )
    return row


def summarize(rows, key):
    items = [r["policies"][key] for r in rows]
    leads = [x for item in items for x in item["leads"]]
    false = sum(i["false"] for i in items)
    return dict(
        timely=sum((x or 0) >= 360 for x in leads),
        total=len(leads),
        missed=leads.count(None),
        false=false,
        weekly=false * 7 / (len(rows) * 6),
        outage_false=sum(i["outage_false"] for i in items),
    )


def choose(summary):
    feasible = [h for h in OPTIONS if summary[str(h)]["weekly"] <= 1]
    if not feasible:
        raise ValueError("No feasible policy on calibration")
    return min(feasible, key=lambda h: (-summary[str(h)]["timely"], summary[str(h)]["false"], h))


def main():
    paths = [
        Path(__file__),
        Path(ref.__file__),
        ref.ROOT / "scripts/evaluate_crossing_risk_followup.py",
        ref.ROOT / "src/wlm/data/generator.py",
        ref.ROOT / "params.yaml",
        ref.ROOT / "config/tank.yaml",
    ]
    for tag in ("wlm-forecast-6h", "wlm-forecast-24h"):
        paths.extend(
            FORECAST_CACHE / tag / name
            for name in ["model.joblib", "profile.json", "feature_list.json"]
        )
    hashes = {str(p.relative_to(ref.ROOT).as_posix()): ref.digest(p) for p in paths}
    options = OPTIONS
    with ProcessPoolExecutor(max_workers=4) as pool:
        for stage, (stamp, seed, n, mult) in STAGES.items():
            rows = list(pool.map(run_pair, [(stamp, seed + i, mult, options) for i in range(n)]))
            summary = {key: summarize(rows, key) for key in rows[0]["policies"]}
            if stage == "calibration":
                selected = choose(summary)
                ref.json_write(
                    OUT / "freeze.json", dict(selected=selected, hashes=hashes, stages=STAGES)
                )
                options = [selected]
            assert json.loads((OUT / "freeze.json").read_text())["selected"] == selected
            ref.json_write(OUT / f"{stage}.json", dict(summary=summary, runs=rows))
            print(stage, selected, summary, flush=True)


if __name__ == "__main__":
    main()
