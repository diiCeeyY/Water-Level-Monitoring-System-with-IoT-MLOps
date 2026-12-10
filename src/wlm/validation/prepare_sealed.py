"""Generate and retain an isolated context-plus-test sealed dataset."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.tank import load_tank_config

CONTEXT_DAYS = 8


def retain_evaluation_window(
    measurements: pd.DataFrame,
    events: pd.DataFrame,
    *,
    context_start: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the preceding boundary sample, serving context, test telemetry and test labels."""
    telemetry = measurements.copy()
    telemetry["ts"] = pd.to_datetime(telemetry["ts"], utc=True)
    preceding = telemetry.loc[telemetry["ts"].le(context_start)].tail(1)
    if preceding.empty:
        raise ValueError("No telemetry sample exists at or before context_start.")

    in_window = telemetry.loc[telemetry["ts"].gt(context_start) & telemetry["ts"].lt(test_end)]
    retained = (
        pd.concat([preceding, in_window])
        .drop_duplicates("ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )
    if retained.empty or retained["ts"].max() < test_start:
        raise ValueError("Telemetry does not cover the frozen test interval.")

    labels = events.copy()
    labels["start_time"] = pd.to_datetime(labels["start_time"], utc=True)
    labels["end_time"] = pd.to_datetime(labels["end_time"], utc=True)
    labels = labels.loc[
        labels["end_time"].gt(test_start) & labels["start_time"].lt(test_end)
    ].reset_index(drop=True)
    return retained, labels


def generate_sealed_dataset(
    params_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int,
    split_days: tuple[int, int, int],
    context_days: int = CONTEXT_DAYS,
) -> None:
    """Generate once and atomically write only the sealed context and test interval."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite sealed data: {destination}")
    if context_days <= 0 or any(days <= 0 for days in split_days):
        raise ValueError("Context and split durations must all be positive.")

    with Path(params_path).open(encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)
    if not isinstance(config, dict) or not isinstance(config.get("generator"), dict):
        raise ValueError("params file must contain a generator mapping.")
    if not isinstance(config.get("split"), dict):
        raise ValueError("params file must contain a split mapping.")

    generator_params = config["generator"]
    days = int(generator_params["days"])
    if sum(split_days) != days:
        raise ValueError("Split durations must sum to generator.days.")
    generator_params["seed"] = seed
    config["split"]["days"] = list(split_days)
    dataset_params = {**generator_params, "split": config["split"]}

    start = pd.Timestamp(generator_params["start_time"])
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    test_start = start + pd.Timedelta(days=sum(split_days[:2]))
    test_end = start + pd.Timedelta(days=days)
    context_start = test_start - pd.Timedelta(days=context_days)

    measurements, events = generate_dataset(dataset_params, load_tank_config())
    measurements, events = retain_evaluation_window(
        measurements,
        events,
        context_start=context_start,
        test_start=test_start,
        test_end=test_end,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        staged.mkdir()
        measurements.to_parquet(staged / "historical_90d.parquet", index=False)
        events.to_parquet(staged / "events_90d.parquet", index=False)
        os.replace(staged, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--split-days",
        type=int,
        nargs=3,
        metavar=("TRAIN", "VALIDATION", "TEST"),
        required=True,
    )
    args = parser.parse_args()
    generate_sealed_dataset(
        args.params,
        args.out,
        seed=args.seed,
        split_days=tuple(args.split_days),
    )
    print(f"Wrote sealed dataset to {args.out}.")


if __name__ == "__main__":
    main()
