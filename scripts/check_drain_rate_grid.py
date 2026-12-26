"""Compare slow-drain rate resolution while preserving the alert thresholds."""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from wlm.data.generator import generate_dataset
from wlm.features import drain
from wlm.tank import load_tank_config
from wlm.training.train_anomaly import _train_anomaly

# The canonical late case is diagnostic. The other seeds are independent replays.
DIAGNOSTIC_SEED = 20261256
FRESH_SEEDS = (20270305, 20270306, 20270307)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/development/drain_rate_grid.json")
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path("params.yaml").read_text())
    original = drain._flow_evidence

    def finer_rates(values, usable, rates, **kwargs):
        if np.array_equal(rates, [0, 4, 7, 10]):
            rates = np.array([0, 4, 5, 6, 7, 8, 9, 10])
        return original(values, usable, rates, **kwargs)

    report = {
        "scope": (
            "Offline comparison. One fixed rate grid evaluated against the existing grid "
            "with unchanged thresholds and deadlines."
        ),
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "fresh_seeds": list(FRESH_SEEDS),
        "results": {},
    }
    for seed in (DIAGNOSTIC_SEED, *FRESH_SEEDS):
        raw, events = generate_dataset(
            dict(config["generator"], seed=seed, split=config["split"]), load_tank_config()
        )
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            readings, labels = work / "readings.parquet", work / "events.parquet"
            raw.to_parquet(readings)
            events.to_parquet(labels)
            incumbent, _, _ = _train_anomaly(readings, labels, report_dir=work)
            with patch.object(drain, "_flow_evidence", finer_rates):
                candidate, _, _ = _train_anomaly(readings, labels, report_dir=work)
            report["results"][str(seed)] = {
                "incumbent": incumbent["test"],
                "finer_rate_grid": candidate["test"],
            }
        print(
            seed,
            incumbent["test"]["first_detection_minutes"].get("slow"),
            candidate["test"]["first_detection_minutes"].get("slow"),
            candidate["test"]["false_alarms_per_week"],
            flush=True,
        )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
