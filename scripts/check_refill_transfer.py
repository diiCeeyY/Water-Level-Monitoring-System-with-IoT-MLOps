"""Evaluate a 24h candidate across independent simulations without registry writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor

from wlm.data.generator import generate_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.tank import load_tank_config
from wlm.training.gate import evaluate_forecast_gate
from wlm.training.split import apply_split, load_split_boundaries
from wlm.validation.sealed_eval import summarize_horizon

TRAIN_SEEDS = tuple(range(20270501, 20270511))
TEST_SEEDS = (
    20261121,
    *range(20270301, 20270305),
    *range(20270601, 20270605),
    *range(20270801, 20270805),
    *range(20270901, 20270907),
)
FOLLOWUP_SEEDS = tuple(range(20271001, 20271013))
FRESH_SEEDS = tuple(range(20271101, 20271113))
PERSISTENCE_WEIGHT = 0.2
FEEDBACK_GAIN = 0.1
FEATURES = [
    "level",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "outflow_lph_6h",
    "outflow_lph_24h",
    "outflow_lph_7d",
    "pump_frac_6h",
    "rise_during_pump_6h",
    "delta_1h",
    "expected_outflow_next24h_L",
]
TARGET = "target_level_24h"


def dataset(seed, config, bundle):
    raw, events = generate_dataset(
        dict(config["generator"], seed=seed, split=config["split"]), load_tank_config()
    )
    frame = build_forecasting_features(resample_to_grid(raw), profile=bundle.profile)
    frame["target_time"] = frame.time + pd.Timedelta(days=1)
    return frame, events


def feedback_forecast(level, learned, tank):
    """Use one chronological device stream on the regular 15-minute grid."""
    # Below pump start, persistence is unreliable after a potential refill.
    # Use the midpoint of the configured operating range as a neutral anchor.
    start = tank.pump_on_at_or_below_pct
    midpoint = (start + tank.pump_off_at_or_above_pct) / 2
    anchor = level.mask(level.lt(start), midpoint)
    base = (anchor + learned) / 2
    # The observation now resolves the prediction made one day ago. Use
    # only observations inside the operating regime to estimate recent drift.
    matured = (level - base.shift(96)).where(level.ge(start))
    recent = matured.rolling(96, min_periods=24).mean().fillna(0.0)
    return base + FEEDBACK_GAIN * recent


def fit(config, bundle, split):
    train, validation, streams = [], [], []
    for seed in TRAIN_SEEDS:
        frame, events = dataset(seed, config, bundle)
        streams.append(frame)
        # Only the supervised fitting rows use labels to identify normal targets.
        for event in events.loc[events.event_type.eq("supply_outage")].itertuples():
            start = pd.Timestamp(event.start_time)
            end = pd.Timestamp(event.end_time) + pd.Timedelta(hours=6)
            frame.loc[frame.target_time.between(start, end), TARGET] = np.nan
        tr, val, _ = apply_split(
            frame.dropna(subset=["level"]), split, horizon_col=TARGET, horizon_steps=96
        )
        train.append(tr)
        validation.append(val)
    tr = pd.concat(train, ignore_index=True)
    val = pd.concat(validation, ignore_index=True)
    model = LGBMRegressor(
        n_estimators=80, num_leaves=12, min_child_samples=150, n_jobs=2, verbosity=-1
    )
    model.fit(tr[FEATURES], tr[TARGET])
    # Center errors separately for low and ordinary issue levels on validation only.
    learned = model.predict(val[FEATURES])
    residual = val[TARGET] - learned
    offsets = residual.groupby(val.level.lt(40)).mean()
    # Estimate a single intercept from normal validation errors before
    # applying the low-level guard. No evaluation labels enter prediction.
    incumbent = bundle.predict(val)
    blend_error = (residual + val[TARGET] - incumbent) / 2
    guarded_offset = calibrate_guarded(val.level, incumbent, learned, val[TARGET])
    # Center the combined prediction using the independent validation rows.
    persistence_offset = (val[TARGET] - persistence_blend(val.level, learned)).mean()
    tank = load_tank_config()
    errors = []
    for stream in streams:
        predictions = feedback_forecast(stream.level, model.predict(stream[FEATURES]), tank)
        validation_rows = stream.time.ge(split.val_start) & stream.target_time.lt(split.test_start)
        errors.append((stream[TARGET] - predictions).loc[validation_rows])
    feedback_offset = pd.concat(errors).mean()
    return model, offsets, blend_error.mean(), guarded_offset, persistence_offset, feedback_offset


def persistence_blend(level, learned, offset=0.0):
    """Anchor the transfer forecast to the level measured at issue time."""
    return np.clip(PERSISTENCE_WEIGHT * level + (1 - PERSISTENCE_WEIGHT) * learned + offset, 0, 100)


def calibrate_guarded(level, incumbent, challenger, actual):
    """Center the actual guarded forecasts over all normal validation rows."""
    eligible = level.ge(40)
    if not eligible.any():
        return 0.0
    # Only ordinary rows can absorb a correction. Account for clipping at
    # the tank limits while keeping the predictions below 40% untouched.
    from scipy.optimize import brentq

    def error(offset):
        return (guarded_ensemble(level, incumbent, challenger, offset) - actual).mean()

    if error(-100) > 0 or error(100) < 0:
        raise ValueError("Cannot calibrate without changing protected low-level forecasts")
    return brentq(error, -100, 100)


def guarded_ensemble(level, incumbent, challenger, offset):
    """Keep the incumbent at low or unknown levels where transfer is unreliable."""
    blend = np.clip((incumbent + challenger) / 2 + offset, 0, 100)
    return np.where(level.ge(40), blend, incumbent)


def offline_gate_failures(result):
    """Run the existing numerical checks. This experiment has no deployable bundle."""
    metrics = result["feedback"]
    decision = evaluate_forecast_gate(
        challenger_metrics={
            "mae": metrics["model_mae_pp"],
            "mae_low": metrics["low_level_model_mae_pp"],
            "bias": metrics["pooled_bias_pp"],
            "normal_bias": metrics["normal_bias_pp"],
        },
        persistence_metrics={
            "mae": metrics["baseline_mae_pp"]["persistence"],
            "mae_low": metrics["low_level_baseline_mae_pp"]["persistence"],
        },
        champion_metrics={"mae": result["incumbent"]["model_mae_pp"]},
        max_abs_normal_bias=metrics["normal_bias_limit_pp"],
    )
    return [] if decision.promoted else decision.reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("reports/development/forecast_feedback.json")
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path("params.yaml").read_text())
    bundle = ForecastBundle.load("models/wlm-forecast-24h")
    split = load_split_boundaries()
    model, offsets, offset, guarded_offset, persistence_offset, feedback_offset = fit(
        config, bundle, split
    )
    report = {
        "scope": "Offline. Feedback explored on 31 development seeds, then 12 fresh simulations.",
        "feedback_offset_pp": feedback_offset,
        "feedback_gain": FEEDBACK_GAIN,
        "training_seeds": TRAIN_SEEDS,
        "fresh_seeds": FRESH_SEEDS,
        "persistence_offset_pp": persistence_offset,
        "persistence_weight": PERSISTENCE_WEIGHT,
        "ensemble_offset_pp": offset,
        "guarded_offset_pp": guarded_offset,
        "normal_validation_offsets_pp": {"low": offsets[True], "ordinary": offsets[False]},
        "feedback_metric_failures": {},
        "test": {},
    }
    for seed in (*TEST_SEEDS, *FOLLOWUP_SEEDS, *FRESH_SEEDS):
        frame, events = dataset(seed, config, bundle)
        test = frame.loc[frame.time.ge(split.test_start) & frame.target_time.lt(split.end)]
        feedback = feedback_forecast(
            frame.level, model.predict(frame[FEATURES]), load_tank_config()
        )
        incumbent = bundle.predict(test)
        challenger = model.predict(test[FEATURES])
        candidate = challenger + test.level.lt(40).map(offsets)
        aligned = pd.DataFrame(
            dict(
                target_time=test.target_time,
                level_now=test.level,
                y_true=test[TARGET],
                y_persist=test.level,
                y_seasonal=test.level,
            )
        )
        result = {
            label: summarize_horizon(aligned.assign(y_pred=pred), events, "24h")
            for label, pred in (
                ("incumbent", incumbent),
                ("feedback", (feedback.loc[test.index] + feedback_offset).clip(0, 100)),
                ("guarded_ensemble", guarded_ensemble(test.level, incumbent, challenger, offset)),
                (
                    "guard_calibrated",
                    guarded_ensemble(test.level, incumbent, challenger, guarded_offset),
                ),
                ("candidate", candidate.clip(0, 100)),
                (
                    "persistence_blend",
                    persistence_blend(test.level, challenger, persistence_offset),
                ),
            )
        }
        report["feedback_metric_failures"][str(seed)] = offline_gate_failures(result)
        report["test"][str(seed)] = result
        print(seed, result["feedback"]["normal_bias_pp"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
