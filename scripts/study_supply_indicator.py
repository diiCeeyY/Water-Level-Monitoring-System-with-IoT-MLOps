"""Hypothetical upstream status experiment. The current device has no such signal."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import study_demand_twins as twins
from study_demand_twins import OUT, H, ref

STAGES = {
    "ordinary_long": (981000, 1.0, 50),
    "heavy_long": (982000, 2.5, 50),
    "ordinary_short": (983000, 1.0, 2),
    "heavy_short": (984000, 2.5, 2),
}
N = 12


def trigger(down, reserve, expected):
    # Only current and previous status bits, never the future outage duration.
    return down.rolling(2).sum().eq(2) & reserve.gt(0) & expected.ge(reserve)


def check(task):
    seed, mult, duration = task
    start = pd.Timestamp("2045-04-01", tz="UTC")
    params = ref.generation_params(seed, 15, [9, 4, 2], daily_consumption_multiplier=mult)
    params["start_time"] = start.isoformat()
    params["event_catalogue"] = {
        "supply_outage": dict(
            event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[duration, duration]
        )
    }
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    raw, events = ref.generate_dataset(params, tank)
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    onset = pd.Timestamp(events.start_time.iloc[0])
    end = pd.Timestamp(events.end_time.iloc[0])
    crossings = ref.find_critical_crossings(raw)
    targets = [t for t in crossings if onset <= t < end]
    models = ref.load_forecasters()
    original = twins.signals(raw, start, models, [0])["0"]
    grid = ref.resample_to_grid(raw)
    # Oracle experiment only. Synthesize a perfect upstream switch for each tick.
    down = grid.time.ge(onset) & grid.time.lt(end)
    _, diag = ref.build_issue_features(raw, profile=models[0].profile)
    safe = grid.valid_frac.ge(0.8) & ~diag.str.startswith("sensor_")
    risk = trigger(down, grid.volume_l - 0.15 * tank.capacity_l, twins.project(grid, 24))
    scored = grid.time.ge(start + 168 * H) & grid.time.lt(start + 312 * H)
    added = ref.candidate_alerts(
        times=grid.time[scored],
        levels=grid.level[scored].to_numpy(),
        eligible=safe[scored].to_numpy(),
        scores=risk[scored].to_numpy(dtype=float),
        threshold=1.0,
    )
    row = dict(
        seed=seed,
        onset=onset.isoformat(),
        end=end.isoformat(),
        targets=[t.isoformat() for t in targets],
        less_than_six_hours=sum(t - onset < 6 * H for t in targets),
    )
    # Independent shadow channel, no suppression of baseline alerts.
    for key, alerts in [("base", original), ("switch", added), ("combined", original + added)]:
        times = sorted(x["time"] for x in alerts)
        leads = [
            max(
                ((t - x).total_seconds() / 60 for x in times if max(onset, t - 48 * H) <= x <= t),
                default=None,
            )
            for t in targets
        ]
        row[key] = dict(
            leads=leads,
            decisions=[x.isoformat() for x in times],
            false=ref.alert_metrics(alerts, crossings)[1],
        )
    return row


def summarize(rows):
    summary = dict(
        crossings=sum(len(r["targets"]) for r in rows),
        early=sum(r["less_than_six_hours"] for r in rows),
    )
    for key in ("base", "switch", "combined"):
        summary[key] = dict(
            timely=sum((x or 0) >= 360 for r in rows for x in r[key]["leads"]),
            false=sum(r[key]["false"] for r in rows),
        )
    return summary


if __name__ == "__main__":
    result = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for stage, (seed, mult, duration) in STAGES.items():
            rows = list(pool.map(check, [(seed + i, mult, duration) for i in range(N)]))
            result[stage] = dict(summary=summarize(rows), runs=rows)
            print(stage, summarize(rows), flush=True)
    ref.json_write(
        OUT / "hypothetical.json",
        dict(
            script=ref.digest(Path(__file__)),
            parent=ref.digest(Path(twins.__file__)),
            stages=result,
        ),
    )
