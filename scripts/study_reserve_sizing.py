"""Compare fixed reserve settings at matched outage onsets in fresh simulations."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import study_reserve as parent

ref = parent.ref
OUT = parent.OUT / "sizing"
STARTS = (35, 50)
BANDS = ((35, 50), (50, 70), (70, 91))
SCORE_START = 7 * 1440
SCORE_END = 13 * 1440


def healthy(seed, factor, date, threshold):
    params = ref.generation_params(seed, 15, [9, 4, 2], daily_consumption_multiplier=factor)
    params["start_time"] = date
    tank = ref.load_tank_config(ref.ROOT / "config/tank.yaml")
    _, _, balance = parent.generate_dataset_with_water_balance(
        params, replace(tank, pump_on_at_or_below_pct=threshold)
    )
    return balance, tank


def development(task):
    seed, factor = task
    balance, tank = healthy(seed, factor, "2049-01-01T00:00:00Z", 35)
    prefix = np.r_[0.0, balance.consumption_l.cumsum()]
    onsets = np.arange(SCORE_START, SCORE_END, 15)
    demand = prefix[onsets + 360] - prefix[onsets]
    return factor, demand.tolist(), tank.capacity_l, tank.critical_level_pct


def first_crossing(reserve, cumulative):
    # A measurement at onset precedes the first minute of withdrawal.
    hits = np.flatnonzero(np.r_[0.0, cumulative] >= reserve - 1e-8)
    return int(hits[0]) if hits.size else None


def evaluation(task):
    seed, factor = task
    baseline, tank = healthy(seed, factor, "2049-04-01T00:00:00Z", 35)
    candidate, _ = healthy(seed, factor, "2049-04-01T00:00:00Z", 50)
    cols = ["time", "consumption_l", "sensor_noise_cm"]
    pd.testing.assert_frame_equal(baseline[cols], candidate[cols])
    starts = {}
    for threshold, trace in zip(STARTS, (baseline, candidate), strict=True):
        pump = trace.pump_on
        starts[str(threshold)] = dict(
            starts=int((pump & ~pump.shift(fill_value=False)).iloc[SCORE_START:SCORE_END].sum()),
            runtime_min=int(pump.iloc[SCORE_START:SCORE_END].sum()),
        )
    grid = np.arange(SCORE_START, SCORE_END, 15)
    level = baseline.true_level_pct_before.to_numpy()
    pump_off = ~baseline.pump_on.to_numpy()
    rng = np.random.default_rng(seed + 20000)
    cases = []
    for low, high in BANDS:
        eligible = grid[(level[grid] >= low) & (level[grid] < high) & pump_off[grid]]
        onset = int(rng.choice(eligible))
        demand = baseline.consumption_l.iloc[onset : onset + 1440].cumsum().to_numpy()
        entry = dict(
            band_pct=[low, high],
            time=baseline.time.iloc[onset].isoformat(),
            demand_6h_l=float(demand[359]),
            demand_24h_l=float(demand[-1]),
            policies={},
        )
        for threshold, trace in zip(STARTS, (baseline, candidate), strict=True):
            reserve = float(trace.volume_before_l.iloc[onset]) - (
                tank.capacity_l * tank.critical_level_pct / 100
            )
            entry["policies"][str(threshold)] = dict(
                reserve_l=reserve, crossing_min=first_crossing(reserve, demand)
            )
        cases.append(entry)
    return dict(seed=seed, factor=factor, healthy=starts, cases=cases)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        train = list(
            pool.map(
                development,
                [(1100000 + i + 6 * k, f) for k, f in enumerate((1, 2.5)) for i in range(6)],
            )
        )
        estimates = {}
        for factor in (1, 2.5):
            demand = np.concatenate([d for f, d, _, _ in train if f == factor])
            estimates[str(factor)] = dict(
                windows=len(demand),
                quantile_l={str(p): float(np.quantile(demand, p)) for p in (0.5, 0.9, 0.95, 0.99)},
            )
        ref.json_write(
            OUT / "freeze.json",
            dict(
                script=ref.digest(Path(__file__)),
                estimates=estimates,
                bands=BANDS,
                thresholds=STARTS,
                nominal_reserve_l={str(t): train[0][2] * (t - train[0][3]) / 100 for t in STARTS},
            ),
        )
        rows = list(
            pool.map(
                evaluation,
                [(1110000 + i + 12 * k, f) for k, f in enumerate((1, 2.5)) for i in range(12)],
            )
        )
    summary = {}
    for factor in (1, 2.5):
        group = [r for r in rows if r["factor"] == factor]
        summary[str(factor)] = {}
        for threshold in map(str, STARTS):
            times = [c["policies"][threshold]["crossing_min"] for r in group for c in r["cases"]]
            summary[str(factor)][threshold] = dict(
                cases=len(times),
                within_six=sum(t is not None and t <= 360 for t in times),
                crossings=sum(t is not None for t in times),
                **{
                    m: sum(r["healthy"][threshold][m] for r in group)
                    for m in ("starts", "runtime_min")
                },
            )
    ref.json_write(OUT / "evaluation.json", dict(summary=summary, runs=rows))
    print(estimates, summary, flush=True)


if __name__ == "__main__":
    main()
