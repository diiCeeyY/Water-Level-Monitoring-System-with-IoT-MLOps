"""Paired development replay with fixed loss thresholds and two decision cadences."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import study_outlet_meter as meter
from study_level_ablation import digest, json_write

OUT = meter.OUT / "cadence"
STAGES = {"evaluation": ("2040-01-01", 931000, 10, 8), "stress": ("2040-04-01", 932000, 6, 6)}


def expand(grid):
    """Carry only the last known diagnosis for the next two 5-minute ticks."""
    assert grid.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    ticks = pd.date_range(grid.time.iloc[0], periods=3 * len(grid), freq="5min", name="time")
    return grid.set_index("time")[["seed", "current"]].reindex(ticks, method="ffill").reset_index()


def build(task):
    stage, i, choice = task
    meter.base.STAGES[stage] = STAGES[stage]
    seed = STAGES[stage][1] + i
    counters = {}

    def simulate(cfg, config):
        raw, labels, balance = meter.generate_dataset_with_water_balance(cfg, config)
        flows = balance.set_index("time")
        counters["outlet"] = meter.totalizer(flows.consumption_l, seed)
        counters["upstream"] = meter.totalizer(flows.consumption_l + flows.leak_l, seed)
        return raw, labels

    bundle = meter.base.AnomalyBundle.load(meter.tank.BUNDLE)
    with patch.object(meter.base, "generate_dataset", simulate):
        raw, grid, events = meter.base.generate(stage, i, bundle)
    f = expand(grid)
    assert len(f) == 8064 and grid.time.tolist() == f.time.iloc[::3].tolist()
    for key, counter in counters.items():
        estimates = meter.rates(raw, counter, f.time)
        f[key + "_fast"] = estimates.fast
        f[key + "_slow"] = estimates.slow_rate
        original = meter.rates(raw, counter, grid.time)
        grid[key + "_fast"] = original.fast
        grid[key + "_slow"] = original.slow_rate
        assert (meter.detect(f, key, **choice)[::3] == meter.detect(grid, key, **choice)).all()
    return grid, f, events


def run(stage):
    protocol = meter.OUT / "protocol.json"
    frozen = json.loads(protocol.read_text())
    assert frozen["hashes"]["script"] == digest(Path(meter.__file__))
    reference = meter.tank.OUT / "protocol.json"
    assert digest(reference) == frozen["hashes"]["baseline"]
    assert json.loads(reference.read_text())["hashes"] == meter.tank.fingerprints()
    choice = frozen["choice"]
    tasks = [(stage, i, choice) for i in range(sum(STAGES[stage][2:]))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(build, tasks))
    results = {}
    for i, minutes in enumerate((15, 5)):
        runs = [(x[i], x[2]) for x in pairs]
        results[str(minutes)] = {
            arm: meter.score(runs, arm, choice) for arm in ("outlet", "upstream")
        }
        print(stage, minutes, results[str(minutes)]["outlet"]["summary"])
    json_write(
        OUT / f"{stage}.json",
        dict(
            script=digest(Path(__file__)),
            protocol=digest(protocol),
            stage=STAGES[stage],
            choice=choice,
            results=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    run(args.stage)
