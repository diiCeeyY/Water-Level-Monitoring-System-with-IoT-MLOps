"""Compare a causal 24-hour bias correction on fixed development-only seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.features.telemetry import raw_diagnostics
from wlm.models.bundle import ForecastBundle
from wlm.tank import load_tank_config
from wlm.training.split import load_split_boundaries
from wlm.validation.sealed_eval import summarize_horizon

SEEDS = (20270301, 20270302, 20270303, 20270304)
STEPS_PER_DAY = 96


def corrections(frame, predictions, eligible):
    """Use matured errors conditioned on the refill cycle's issue level."""
    # The cutoff is the midpoint of the configured refill band.
    tank = load_tank_config()
    midpoint = (tank.pump_on_at_or_below_pct + tank.pump_off_at_or_above_pct) / 2
    band = frame.level.ge(midpoint)
    errors = frame.target_level_24h - predictions
    correction = pd.Series(0.0, index=frame.index)
    for regime in (False, True):
        issue_mask = eligible & band.eq(regime)
        # Move each error to the tick when its target becomes observable.
        matured_errors = errors.where(issue_mask).shift(STEPS_PER_DAY)
        matured_errors = matured_errors.where(frame.usable_truth)
        recent = matured_errors.rolling(7 * STEPS_PER_DAY, min_periods=STEPS_PER_DAY)
        correction.loc[issue_mask] = recent.mean().fillna(0).clip(-3, 3).loc[issue_mask]
    return correction


def evaluate(raw, events, bundle):
    split = load_split_boundaries()
    grid = resample_to_grid(raw)
    frame = build_forecasting_features(grid, profile=bundle.profile)
    diagnosis = raw_diagnostics(raw, grid.time)
    valid = grid.valid_frac.ge(0.8) & diagnosis.failed_pump_attempts.eq(0)
    frame["usable_truth"] = valid
    preds = bundle.predict(frame)
    eligible = frame.time.ge(split.test_start) & frame.level.ge(40) & valid
    delta = corrections(frame, preds, eligible)
    # The model is already fixed during validation. Start collecting errors
    # then so the first test issue has a week of matured errors available.
    primed = corrections(frame, preds, frame.time.ge(split.val_start) & frame.level.ge(40) & valid)
    aligned = pd.DataFrame(
        {
            "target_time": frame.time + pd.Timedelta(days=1),
            "level_now": frame.level,
            "y_true": frame.target_level_24h,
            "y_persist": frame.level,
            "y_seasonal": frame.level,
        }
    )
    select = frame.time.ge(split.test_start) & aligned.target_time.lt(split.end)
    return {
        label: summarize_horizon(aligned.assign(y_pred=prediction).loc[select], events, "24h")
        for label, prediction in (
            ("incumbent", preds),
            ("conditioned", np.clip(preds + delta, 0, 100)),
            ("validation_primed", np.clip(preds + primed, 0, 100)),
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("models/wlm-forecast-24h"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/development/refill_bias_followup.json")
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path("params.yaml").read_text())
    bundle = ForecastBundle.load(args.bundle)
    comparisons = {}
    for seed in args.seeds:
        raw, events = generate_dataset(
            dict(config["generator"], seed=seed, split=config["split"]), load_tank_config()
        )
        result = evaluate(raw, events, bundle)
        comparisons[str(seed)] = result
        print(seed, {k: round(v["normal_bias_pp"], 3) for k, v in result.items()}, flush=True)
    args.out.write_text(
        json.dumps(
            {
                "scope": "Offline development. Bias correction uses only matured readings.",
                "test": comparisons,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
