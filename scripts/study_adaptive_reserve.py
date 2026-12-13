"""Frozen daily reserve schedule fitted to separate historical telemetry."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import study_reserve as parent

from wlm.data.generator import generate_dataset_with_water_balance

ref = parent.ref
OUT = parent.OUT / "adaptive"


def fit_schedule(raw, capacity):
    grid = ref.resample_to_grid(raw)
    valid = grid.valid_frac.ge(0.8) & grid.pump_frac.eq(0)
    drop = -grid.volume_l.diff().where(valid & valid.shift(fill_value=False))
    # Clock-bucket mean of signed observed withdrawal, excluding pump intervals.
    bucket = grid.time.dt.hour * 4 + grid.time.dt.minute // 15
    mean = drop.groupby(bucket).mean().reindex(range(96))
    mean = mean.fillna(drop.mean()).clip(lower=0)
    # Future buckets 1..24 are learned from this past training period only.
    use = np.array([sum(mean.iloc[(i + j) % 96] for j in range(1, 25)) for i in range(96)])
    return np.clip(15 + 100 * use / capacity, 35, 80)


def run(task):
    seed, factor, outage = task
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    train = ref.generation_params(seed + 10000, 14, [10, 2, 2], daily_consumption_multiplier=factor)
    train["start_time"] = "2048-01-01T00:00:00Z"
    raw, _ = ref.generate_dataset(train, tank)
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    learned = fit_schedule(raw, tank.capacity_l)
    params = ref.generation_params(seed, 15, [9, 4, 2], daily_consumption_multiplier=factor)
    params["start_time"] = "2048-04-01T00:00:00Z"
    if outage:
        params["event_catalogue"] = {
            "supply_outage": dict(
                event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[6, 50]
            )
        }
    schedule = np.tile(np.repeat(learned, 15), 15)
    row = dict(seed=seed, factor=factor, outage=outage, schedule=learned.tolist(), policies={})
    reference = None
    for name, threshold, plan in [("35", 35, None), ("50", 50, None), ("adaptive", 35, schedule)]:
        raw, events, b = generate_dataset_with_water_balance(
            params, replace(tank, pump_on_at_or_below_pct=threshold), pump_start_schedule=plan
        )
        if reference is None:
            reference = b
        pd.testing.assert_frame_equal(
            reference[["consumption_l", "sensor_noise_cm"]], b[["consumption_l", "sensor_noise_cm"]]
        )
        raw["ts"] = pd.to_datetime(raw.ts, utc=True)
        first = pd.Timestamp(params["start_time"])
        score = b.time.ge(first + 168 * ref.H) & b.time.lt(first + 312 * ref.H)
        crossings = [
            t
            for t in ref.find_critical_crossings(raw)
            if first + 168 * ref.H <= t < first + 312 * ref.H
        ]
        onset = pd.Timestamp(events.start_time.iloc[0]) if outage else None
        end = pd.Timestamp(events.end_time.iloc[0]) if outage else None
        targets = [t for t in crossings if outage and onset <= t < end]
        row["policies"][name] = dict(
            crossings=[t.isoformat() for t in crossings],
            early=sum(t - onset < 6 * ref.H for t in targets),
            starts=int((b.pump_on & ~b.pump_on.shift(fill_value=False) & score).sum()),
            runtime=int(b.pump_on[score].sum()),
        )
    return row


if __name__ == "__main__":
    tasks = [
        (1011000 + i + 8 * k, factor, outage)
        for k, factor in enumerate((1, 2.5))
        for i in range(8)
        for outage in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, tasks))
    summary = {}
    for factor in (1, 2.5):
        for outage in (False, True):
            members = [r for r in rows if r["factor"] == factor and r["outage"] == outage]
            summary[f"{factor}_{outage}"] = {
                key: dict(
                    crossings=sum(len(r["policies"][key]["crossings"]) for r in members),
                    early=sum(r["policies"][key]["early"] for r in members),
                    starts=sum(r["policies"][key]["starts"] for r in members),
                    runtime=sum(r["policies"][key]["runtime"] for r in members),
                )
                for key in ("35", "50", "adaptive")
            }
    ref.json_write(
        OUT / "results.json",
        dict(
            script=ref.digest(Path(__file__)),
            generator=ref.digest(ref.ROOT / "src/wlm/data/generator.py"),
            summary=summary,
            runs=rows,
        ),
    )
    print(summary, flush=True)
