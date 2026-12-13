"""Run the configured chronological anomaly pipeline in independent scratch directories."""

import json
import tempfile
from pathlib import Path

import yaml

from wlm.data.generator import generate_dataset
from wlm.tank import load_tank_config
from wlm.training.train_anomaly import _train_anomaly

SEEDS = (20261255, 20261256, 20261257, 20270221, 20270222, 20270223)


def main():
    config = yaml.safe_load(Path("params.yaml").read_text())
    results = {}
    for seed in SEEDS:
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
            results[str(seed)] = test
            print(
                seed,
                test["overall_event_recall"],
                test["false_alarms_per_week"],
                test["diagnosis_delays_minutes"],
                flush=True,
            )
    Path("reports/development/anomaly_seeds.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
