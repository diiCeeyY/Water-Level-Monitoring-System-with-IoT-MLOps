"""Matched fixed-reserve sensitivity study, offline only."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd
import study_demand_twins as twins

from wlm.data.generator import generate_dataset_with_water_balance

ref = twins.ref
OUT = twins.OUT / "reserve"


def run(task):
    seed, factor, outage = task
    params = ref.generation_params(seed, 15, [9, 4, 2], daily_consumption_multiplier=factor)
    params["start_time"] = "2047-01-01T00:00:00Z"
    if outage:
        params["event_catalogue"] = {
            "supply_outage": dict(
                event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[6, 50]
            )
        }
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    row = dict(seed=seed, factor=factor, outage=outage, policies={})
    reference = None
    for threshold in (35, 50, 65, 80):
        raw, events, balance = generate_dataset_with_water_balance(
            params, replace(tank, pump_on_at_or_below_pct=threshold)
        )
        raw["ts"] = pd.to_datetime(raw.ts, utc=True)
        if reference is None:
            reference = balance
        pd.testing.assert_frame_equal(
            reference[["consumption_l", "sensor_noise_cm"]],
            balance[["consumption_l", "sensor_noise_cm"]],
        )
        crossings = ref.find_critical_crossings(raw)
        onset = pd.Timestamp(events.start_time.iloc[0]) if outage else None
        end = pd.Timestamp(events.end_time.iloc[0]) if outage else None
        targets = [t for t in crossings if outage and onset <= t < end]
        first = pd.Timestamp(params["start_time"])
        scored = balance.time.ge(first + 168 * ref.H) & balance.time.lt(first + 312 * ref.H)
        pump = balance.pump_on
        starts = pump & ~pump.shift(fill_value=False)
        row["policies"][str(threshold)] = dict(
            crossings=[t.isoformat() for t in targets],
            hours_after_onset=[(t - onset).total_seconds() / 3600 for t in targets],
            starts=int((starts & scored).sum()),
            runtime_min=int(pump[scored].sum()),
            pumped_l=float(balance.pump_inflow_l[scored].sum()),
            min_level=float(balance.true_level_pct_before[scored].min()),
        )
        if onset is not None:
            row["onset"] = onset.isoformat()
    return row


def summarize(rows):
    result = {}
    for key in ("35", "50", "65", "80"):
        items = [r["policies"][key] for r in rows]
        leads = [x for i in items for x in i["hours_after_onset"]]
        result[key] = dict(
            crossings=len(leads),
            within_six=sum(x < 6 for x in leads),
            starts=sum(i["starts"] for i in items),
            runtime_min=sum(i["runtime_min"] for i in items),
            pumped_l=round(sum(i["pumped_l"] for i in items), 2),
        )
    return result


if __name__ == "__main__":
    tasks = [
        (1001000 + i + 16 * k, factor, outage)
        for k, factor in enumerate((1, 2.5))
        for i in range(16)
        for outage in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, tasks))
    summary = {
        f"{factor}_{outage}": summarize(
            [r for r in rows if r["factor"] == factor and r["outage"] == outage]
        )
        for factor in (1, 2.5)
        for outage in (False, True)
    }
    ref.json_write(
        OUT / "results.json", dict(script=ref.digest(Path(__file__)), summary=summary, runs=rows)
    )
    print(summary, flush=True)
