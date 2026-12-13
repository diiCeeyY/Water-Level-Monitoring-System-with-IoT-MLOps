"""Reproduce the frozen heavy-demand runs and audit the outage water balance."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import study_adaptive_reserve as study

ref = study.ref
SOURCE = study.OUT / "results.json"


def trace(saved):
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    params = ref.generation_params(saved["seed"], 15, [9, 4, 2], daily_consumption_multiplier=2.5)
    params["start_time"] = "2048-04-01T00:00:00Z"
    params["event_catalogue"] = {
        "supply_outage": dict(
            event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[6, 50]
        )
    }
    schedule = np.tile(np.repeat(saved["schedule"], 15), 15)
    start = pd.Timestamp(params["start_time"])
    score_start, score_end = start + 168 * ref.H, start + 312 * ref.H
    critical_l = tank.capacity_l * tank.critical_level_pct / 100
    result = {"seed": saved["seed"], "policies": {}}
    for name in ("35", "50", "adaptive"):
        threshold = 35 if name == "adaptive" else int(name)
        raw, events, balance = study.generate_dataset_with_water_balance(
            params,
            replace(tank, pump_on_at_or_below_pct=threshold),
            pump_start_schedule=schedule if name == "adaptive" else None,
        )
        raw["ts"] = pd.to_datetime(raw.ts, utc=True)
        onset = pd.Timestamp(events.start_time.iloc[0])
        end = pd.Timestamp(events.end_time.iloc[0])
        event = balance.loc[balance.time.ge(onset) & balance.time.lt(end)]
        initial = event.iloc[0]
        assert initial.time == onset
        assert event.pump_inflow_l.eq(0).all() and event.leak_l.eq(0).all()
        demand = event.consumption_l.cumsum()
        np.testing.assert_allclose(
            event.volume_after_l, (initial.volume_before_l - demand).clip(lower=0), atol=1e-8
        )
        score = balance.time.ge(score_start) & balance.time.lt(score_end)
        pump = balance.pump_on
        crossings = [t for t in ref.find_critical_crossings(raw) if score_start <= t < score_end]
        assert saved["policies"][name] == dict(
            crossings=[t.isoformat() for t in crossings],
            early=sum(onset <= t < min(end, onset + 6 * ref.H) for t in crossings),
            starts=int((pump & ~pump.shift(fill_value=False) & score).sum()),
            runtime=int(pump[score].sum()),
        )
        last_fill = balance.loc[balance.time.lt(onset) & balance.pump_inflow_l.gt(0), "time"]
        physical_low = event.loc[event.volume_before_l.le(critical_l), "time"]
        if name == "35":
            reference = event[["time", "consumption_l", "sensor_noise_cm"]]
            result.update(
                onset=onset.isoformat(),
                end=end.isoformat(),
                demand_first_six_l=float(demand.iloc[359]),
                demand_total_l=float(demand.iloc[-1]),
            )
        else:
            pd.testing.assert_frame_equal(event[reference.columns], reference)
        result["policies"][name] = dict(
            initial_l=float(initial.volume_before_l),
            start_threshold_pct=float(schedule[int(initial.seq)])
            if name == "adaptive"
            else threshold,
            reserve_l=float(initial.volume_before_l - critical_l),
            last_inflow_minutes_before_onset=(
                (onset - last_fill.iloc[-1]).total_seconds() / 60 if len(last_fill) else None
            ),
            first_physical_low=physical_low.iloc[0].isoformat() if len(physical_low) else None,
            measured_crossings=[t.isoformat() for t in crossings],
        )
    return result


def main():
    source = json.loads(SOURCE.read_text())
    assert source["script"] == ref.digest(Path(study.__file__))
    assert source["generator"] == ref.digest(ref.ROOT / "src/wlm/data/generator.py")
    selected = [r for r in source["runs"] if r["factor"] == 2.5 and r["outage"]]
    assert len(selected) == 8
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(trace, selected))
    ref.json_write(study.OUT / "diagnosis.json", dict(source_sha256=ref.digest(SOURCE), runs=rows))


if __name__ == "__main__":
    main()
