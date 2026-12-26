"""Run the configured chronological anomaly pipeline in independent scratch directories."""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.tank import load_tank_config
from wlm.training.split import load_split_boundaries
from wlm.training.train_anomaly import _train_anomaly

SEEDS = (20261255, 20261256, 20261257, 20270221, 20270222, 20270223)


def missed_observations(raw, events, test):
    """Inspect telemetry only after scoring. Keep every missed event in recall."""
    split = load_split_boundaries()
    start = pd.to_datetime(events.start_time, utc=True)
    end = pd.to_datetime(events.end_time, utc=True)
    relevant = end.gt(split.test_start) & start.le(split.end - pd.Timedelta(minutes=15))
    times = pd.to_datetime(raw.ts, utc=True)
    misses = []
    for kind in ("sensor_spike", "supply_outage"):
        indices = events.index[relevant & events.event_type.eq(kind)]
        delays = test["first_detection_minutes"].get(kind, [])
        for i, delay in zip(indices, delays, strict=True):
            if delay is not None:
                continue
            window = raw.loc[times.between(start[i], end[i], inclusive="left")]
            levels = window.loc[window.sensor_ok, "level_pct"].dropna()
            misses.append(
                {
                    "event_type": kind,
                    "start": start[i].isoformat(),
                    "end": end[i].isoformat(),
                    "samples": len(window),
                    "pump_on_samples": int(window.pump_on.sum()),
                    "minimum_valid_level_pct": float(levels.min()) if len(levels) else None,
                }
            )
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=Path("reports/development/anomaly_seeds.json"))
    args = parser.parse_args()
    config = yaml.safe_load(Path("params.yaml").read_text())
    results = {}
    for seed in args.seeds:
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            measurements, events = generate_dataset(
                dict(config["generator"], seed=seed, split=config["split"]), load_tank_config()
            )
            raw, labels = work / "raw.parquet", work / "events.parquet"
            measurements.to_parquet(raw, index=False)
            events.to_parquet(labels, index=False)
            result, _, _ = _train_anomaly(raw, labels, report_dir=work)
            test = result["test"]
            test["missed_observations"] = missed_observations(measurements, events, test)
            results[str(seed)] = test
            print(
                seed,
                test["overall_event_recall"],
                test["false_alarms_per_week"],
                test["diagnosis_delays_minutes"],
                flush=True,
            )
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
