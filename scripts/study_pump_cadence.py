"""Matched pump checks, using rolling 15-minute buckets at 5-minute offsets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_outage_fallback as reference
import pandas as pd
from check_outage_fallback import ROOT, H, digest, json_write

from wlm.features.anomaly import build_anomaly_features
from wlm.features.forecasting import build_forecasting_features
from wlm.models.rules import diagnose_dataframe

OUT = reference.OUT / "cadence"
STAGES = {
    "diagnostic": ("2042-07-01", 953001, 1),
    "evaluation": ("2043-01-01", 961000, 12),
    "replication": ("2043-04-01", 962000, 12),
}


def shifted_grid(raw, minutes):
    shift = pd.Timedelta(minutes=minutes)
    grid = reference.resample_to_grid(raw.assign(ts=raw.ts - shift))
    grid["time"] += shift
    return grid


def measure(raw, six, day, first):
    parts = []
    for minutes in (0, 5, 10):
        grid = shifted_grid(raw, minutes)
        diag = diagnose_dataframe(build_anomaly_features(grid, raw=raw, profile=six.profile))
        grid["dry"] = diag.eq("pump_no_flow")
        grid["safe"] = grid.valid_frac.ge(0.8) & ~diag.str.startswith("sensor_")
        if minutes == 0:
            f = build_forecasting_features(grid, profile=six.profile)
            eta = [
                reference.compute_a3_forecast_crossing(lvl, a, b)
                for lvl, a, b in zip(grid.level, six.predict(f), day.predict(f), strict=True)
            ]
            grid["missing"] = [v is None for v in eta]
            grid["point"] = [v is not None and 0 < v <= 24 for v in eta]
        parts.append(grid)
    dense = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    # Keep the main ETA at 15 minutes. Only the pump branch receives new ticks.
    dense["missing"] = dense.missing.astype("boolean").ffill()
    dense["point"] = dense.point.eq(True)
    dense = dense.loc[
        dense.time.ge(first + 7 * 24 * H - H) & dense.time.lt(first + 13 * 24 * H)
    ].copy()
    assert len(dense) == 1740 and dense.time.diff().dropna().eq(H / 12).all()
    return dense


def replay(data, minutes, policy, profile):
    grid = data.loc[data.time.dt.minute.mod(minutes).eq(0)].copy()
    n = int(policy.thresholds["pump_no_flow_confirmation_steps"])
    assert n == 2 and policy.thresholds["predicted_warning_hours"] == 24
    grid["confirmed"] = grid.dry.rolling(n).sum().eq(n)
    grid = grid.iloc[60 // minutes :].copy()
    estimates = [
        reference.compute_a2_profile_based(r.volume_l, r.time, profile)
        if r.confirmed and r.missing
        else None
        for r in grid.itertuples()
    ]
    grid["profile_eta"] = pd.Series(estimates, index=grid.index, dtype=float)
    grid["extra"] = grid.profile_eta.gt(0) & grid.profile_eta.le(24)
    signal = grid.point | grid.extra
    alerts = reference.candidate_alerts(
        times=grid.time,
        levels=grid.level.to_numpy(),
        eligible=grid.safe.to_numpy(),
        scores=signal.to_numpy(dtype=float),
        threshold=1.0,
    )
    return alerts, grid


def check(task):
    stamp, seed, outage = task
    first = pd.Timestamp(stamp, tz="UTC")
    six, day, _ = reference.load_forecasters()
    policy = reference.AlertPolicy.load(ROOT / "config/alerts.yaml")
    params = reference.generation_params(seed, 15, [9, 4, 2])
    params["start_time"] = first.isoformat()
    if outage:
        params["event_catalogue"] = {
            "supply_outage": dict(
                event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[50, 50]
            )
        }
    raw, events = reference.generate_dataset(
        params, reference.load_tank_config(ROOT / "config/tank.yaml")
    )
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    data = measure(raw, six, day, first)
    onset = pd.Timestamp(events.start_time.iloc[0]) if outage else None
    crossings = reference.find_critical_crossings(raw)
    targets = [
        t for t in crossings if outage and onset <= t < pd.Timestamp(events.end_time.iloc[0])
    ]
    if not outage:
        assert not crossings
    record = dict(seed=seed, outage=outage, onset=onset.isoformat() if outage else None)
    for minutes in (15, 5):
        alerts, grid = replay(data, minutes, policy, six.profile)
        matches, _ = reference.alert_metrics(alerts, targets)
        _, false = reference.alert_metrics(alerts, crossings)
        for m, t in zip(matches, targets, strict=True):
            m.pop("risk_score", None)
            m["timely_after_onset"] = any(
                max(onset, t - 48 * H) <= a["time"] <= t - 6 * H for a in alerts
            )
            deadline = t - 6 * H
            nearby = grid[grid.time.between(deadline - H, deadline + H)]
            columns = [
                "time",
                "level",
                "safe",
                "dry",
                "confirmed",
                "missing",
                "profile_eta",
                "extra",
            ]
            m["trace"] = (
                nearby[columns]
                .round({"level": 3, "profile_eta": 3})
                .astype(object)
                .where(nearby[columns].notna(), None)
                .to_dict("records")
            )
            for step in m["trace"]:
                step["time"] = step["time"].isoformat()
        record[str(minutes)] = dict(
            decisions=[a["time"].isoformat() for a in alerts], matches=matches, false=false
        )
    return record


def run(stage):
    stamp, first, n = STAGES[stage]
    tasks = [(stamp, first + i, outage) for i in range(n) for outage in (False, True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, tasks))
    summary = {}
    for key in ("15", "5"):
        events = [m for row in rows for m in row[key]["matches"]]
        false = sum(r[key]["false"] for r in rows if not r["outage"])
        summary[key] = dict(
            crossings=len(events),
            timely=sum(m["meets_6h"] for m in events),
            after_onset=sum(m["timely_after_onset"] for m in events),
            control_days=6 * n,
            false=false,
            weekly=false * 7 / (6 * n),
        )
    print(stage, summary, flush=True)
    json_write(
        OUT / f"{stage}.json",
        dict(
            script=digest(Path(__file__)),
            parent=digest(Path(reference.__file__)),
            summary=summary,
            runs=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
