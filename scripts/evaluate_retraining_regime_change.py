"""Evaluate retraining trigger and post-trigger candidates on an isolated shift."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from wlm.data.generate_regime_change import build_regime_change_dataset
from wlm.features.forecasting import GRID_STEP, build_forecasting_features, fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.monitoring.performance import calculate_rolling_mae
from wlm.monitoring.policy import (
    PerformanceCheck,
    RetrainPolicyConfig,
    evaluate_retrain_policy,
)
from wlm.training.evaluate import compute_metrics
from wlm.training.retrain import build_retraining_boundaries
from wlm.training.train_forecast import HORIZONS, train_one_horizon

SCENARIO_DAYS = 21
GENERATOR_SEED = 20261240
CONSUMPTION_MULTIPLIER = 2.5
MORNING_SHIFT_HOURS = 1.5
EVENING_PEAK_MULTIPLIER = 1.3
NIGHT_USAGE_SHARE = 0.04
HORIZON_HOURS = {"6h": 6, "24h": 24}
MODEL_VERSION = "local-serving-cache"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _model_sha256(bundle_path: Path) -> str:
    digest = hashlib.sha256()
    with (bundle_path / "model.joblib").open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_incumbents(cache_dir: Path) -> tuple[dict[str, ForecastBundle], dict[str, Any]]:
    bundles: dict[str, ForecastBundle] = {}
    metadata: dict[str, Any] = {}
    for horizon in HORIZONS:
        path = cache_dir / f"wlm-forecast-{horizon}"
        bundle = ForecastBundle.load(path)
        if bundle.horizon != horizon:
            raise ValueError(f"Cached model at {path} declares horizon {bundle.horizon!r}.")
        val_mae = (bundle.metadata or {}).get("val_mae")
        if not isinstance(val_mae, (int, float)) or not math.isfinite(float(val_mae)):
            raise ValueError(f"Cached {horizon} model is missing a finite validation MAE.")
        bundles[horizon] = bundle
        metadata[horizon] = {
            "model_name": bundle.model_name,
            "version": bundle.version,
            "validation_mae_pp": float(val_mae),
            "model_sha256": _model_sha256(path),
        }
    return bundles, metadata


def _build_scenario_errors(
    grid: pd.DataFrame,
    bundles: dict[str, ForecastBundle],
    scenario_start: pd.Timestamp,
    scenario_end: pd.Timestamp,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for horizon, bundle in bundles.items():
        features = build_forecasting_features(grid, profile=bundle.profile)
        target_col = f"target_level_{horizon}"
        target = features[target_col].to_numpy(dtype=float)
        prediction = bundle.predict(features)
        issue_time = pd.to_datetime(features["time"], utc=True)
        valid = (
            issue_time.ge(scenario_start)
            & issue_time.lt(scenario_end)
            & np.isfinite(target)
            & np.isfinite(prediction)
        )
        selected_times = issue_time.loc[valid]
        rows.append(
            pd.DataFrame(
                {
                    "issue_time": selected_times.to_numpy(),
                    "target_time": (
                        selected_times + pd.Timedelta(hours=HORIZON_HOURS[horizon])
                    ).to_numpy(),
                    "horizon_h": HORIZON_HOURS[horizon],
                    "model_version": MODEL_VERSION,
                    "abs_error": np.abs(prediction[valid.to_numpy()] - target[valid.to_numpy()]),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _rolling_result(
    errors: pd.DataFrame,
    *,
    as_of: pd.Timestamp,
    horizon_h: int,
    window_h: int,
    min_points: int,
) -> dict[str, Any]:
    results = calculate_rolling_mae(
        errors,
        as_of=as_of,
        window_h=window_h,
        min_points=min_points,
    )
    matching = next(
        (
            result
            for result in results
            if result.horizon_h == horizon_h and result.model_version == MODEL_VERSION
        ),
        None,
    )
    if matching is None:
        return {"sample_count": 0, "mae_pp": None}
    return {"sample_count": matching.sample_count, "mae_pp": matching.mae}


def _trigger_timeline(
    errors: pd.DataFrame,
    *,
    scenario_start: pd.Timestamp,
    scenario_end: pd.Timestamp,
    params: dict[str, Any],
    reference_mae: float,
) -> tuple[list[dict[str, Any]], pd.Timestamp | None, float, dict[str, Any]]:
    config = RetrainPolicyConfig.from_params(params)
    monitoring = params.get("monitoring", {})
    if not isinstance(monitoring, dict):
        raise ValueError("monitoring settings must be a mapping.")
    window_h = int(monitoring.get("mae_window_h", 48))
    min_points = int(monitoring.get("mae_min_points", 96))
    threshold_mae = max(
        config.threshold_ratio * reference_mae,
        reference_mae + config.threshold_abs_pp,
    )

    checks: list[PerformanceCheck] = []
    timeline: list[dict[str, Any]] = []
    trigger_at: pd.Timestamp | None = None
    first_valid_24h_at: pd.Timestamp | None = None
    first_valid_24h_count: int | None = None

    for day in range(1, SCENARIO_DAYS):
        checked_at = scenario_start + pd.Timedelta(days=day)
        if checked_at >= scenario_end:
            break
        mae_6h = _rolling_result(
            errors,
            as_of=checked_at,
            horizon_h=6,
            window_h=window_h,
            min_points=min_points,
        )
        mae_24h = _rolling_result(
            errors,
            as_of=checked_at,
            horizon_h=24,
            window_h=window_h,
            min_points=min_points,
        )
        if first_valid_24h_at is None and mae_24h["mae_pp"] is not None:
            first_valid_24h_at = checked_at
            first_valid_24h_count = mae_24h["sample_count"]

        checks.append(
            PerformanceCheck(
                checked_at=checked_at.to_pydatetime(),
                mae_6h_rolling=mae_6h["mae_pp"],
            )
        )
        decision = evaluate_retrain_policy(
            checks,
            reference_mae=reference_mae,
            config=config,
        )
        timeline.append(
            {
                "checked_at": checked_at,
                "mae_6h": mae_6h,
                "mae_24h": mae_24h,
                "consecutive_degraded_checks": decision.consecutive_degraded_checks,
                "reason": decision.reason,
                "should_retrain": decision.should_retrain,
            }
        )
        if decision.should_retrain:
            trigger_at = checked_at
            break

    if first_valid_24h_at is None:
        maturation: dict[str, Any] = {
            "first_valid_rolling_mae_at": None,
            "matured_post_shift_outcomes_at_that_time": None,
        }
    else:
        maturation = {
            "first_valid_rolling_mae_at": first_valid_24h_at,
            "matured_post_shift_outcomes_at_that_time": first_valid_24h_count,
        }
    return timeline, trigger_at, threshold_mae, maturation


def _train_and_evaluate_candidate(
    *,
    grid: pd.DataFrame,
    incumbents: dict[str, ForecastBundle],
    params: dict[str, Any],
    trigger_at: pd.Timestamp,
    scenario_end: pd.Timestamp,
) -> dict[str, Any]:
    retrain = params.get("retrain", {})
    split = params.get("split", {})
    if not isinstance(retrain, dict) or not isinstance(split, dict):
        raise ValueError("retrain and split settings must be mappings.")
    split_days = split.get("days")
    if not isinstance(split_days, list) or len(split_days) < 2:
        raise ValueError("split.days must include training and validation durations.")

    train_days = int(retrain.get("train_window_days", 60))
    validation_days = int(split_days[1])
    holdout_days = int(retrain.get("holdout_days", 2))
    trials = int(retrain.get("lgbm_trials", 2))
    snapshot_boundaries = build_retraining_boundaries(
        trigger_at,
        train_window_days=train_days,
        validation_days=validation_days,
        holdout_days=holdout_days,
    )
    profile = fit_consumption_profile(
        grid,
        train_start=snapshot_boundaries.train_start,
        train_end=snapshot_boundaries.val_start - GRID_STEP,
    )
    candidate_features = build_forecasting_features(grid, profile=profile)
    evaluation_start = trigger_at + pd.Timedelta(days=1)
    evaluation_end = trigger_at + pd.Timedelta(days=15)
    if evaluation_end + pd.Timedelta(hours=24) > scenario_end:
        raise ValueError("The generated scenario is too short for the post-trigger window.")

    results: dict[str, Any] = {}
    for horizon in HORIZONS:
        boundaries = build_retraining_boundaries(
            trigger_at,
            train_window_days=train_days,
            validation_days=validation_days,
            holdout_days=holdout_days,
            max_horizon_steps=HORIZONS[horizon],
        )
        trained = train_one_horizon(
            candidate_features,
            horizon,
            params=params,
            profile=profile,
            mlflow_run=None,
            n_lgbm_trials=trials,
            boundaries=boundaries,
            purge_split_boundaries=True,
        )
        candidate = ForecastBundle(
            model=trained["best_model"],
            horizon=horizon,
            feature_cols=trained["feature_cols"],
            profile=profile,
            model_name=f"offline-candidate-{horizon}",
            version="unregistered",
            metadata={
                "bias_blend_weight": float(trained.get("bias_blend_weight", 0.0)),
                "bias_blend_feature": "level",
            },
        )
        target_col = f"target_level_{horizon}"
        candidate_eval = candidate_features.loc[
            candidate_features["time"].ge(evaluation_start)
            & candidate_features["time"].lt(evaluation_end)
            & candidate_features[target_col].notna()
        ].copy()
        incumbent_features = build_forecasting_features(
            grid,
            profile=incumbents[horizon].profile,
        ).set_index("time", drop=False)
        incumbent_eval = incumbent_features.reindex(candidate_eval["time"])
        if incumbent_eval[target_col].isna().any():
            raise ValueError(f"Incumbent and candidate evaluation rows differ for {horizon}.")
        actual = candidate_eval[target_col].to_numpy(dtype=float)
        if not np.allclose(actual, incumbent_eval[target_col].to_numpy(dtype=float)):
            raise ValueError(f"Models received different targets for {horizon}.")
        candidate_prediction = candidate.predict(candidate_eval)
        incumbent_prediction = incumbents[horizon].predict(incumbent_eval)
        candidate_metrics = compute_metrics(
            actual,
            candidate_prediction,
            candidate_eval["level"].to_numpy(dtype=float),
        )
        incumbent_metrics = compute_metrics(
            actual,
            incumbent_prediction,
            candidate_eval["level"].to_numpy(dtype=float),
        )
        results[horizon] = {
            "selected_model": trained["best_model_name"],
            "internal_retraining_holdout": trained["test_metrics"],
            "later_window": {
                "start_inclusive": evaluation_start,
                "end_exclusive": evaluation_end,
                "sample_count": len(candidate_eval),
                "incumbent": incumbent_metrics,
                "candidate": candidate_metrics,
                "candidate_minus_incumbent_mae_pp": (
                    candidate_metrics["mae"] - incumbent_metrics["mae"]
                ),
                "beats_incumbent_on_mae": (candidate_metrics["mae"] < incumbent_metrics["mae"]),
            },
        }
    return {
        "status": "trained_in_memory",
        "trigger_at": trigger_at,
        "training_boundaries": {
            name: getattr(snapshot_boundaries, name)
            for name in ("start", "train_start", "val_start", "test_start", "end")
        },
        "later_window_definition": {
            "start": evaluation_start,
            "end_exclusive": evaluation_end,
            "description": (
                "Begins 24 hours after trigger; 14 chronological days; targets fully available."
            ),
        },
        "horizons": results,
        "beats_incumbent_on_both_horizons": all(
            results[horizon]["later_window"]["beats_incumbent_on_mae"] for horizon in HORIZONS
        ),
    }


def run_experiment(
    *,
    baseline_path: Path,
    params_path: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(params, dict) or not isinstance(params.get("generator"), dict):
        raise ValueError("params file must define generator settings.")
    params["generator"]["seed"] = GENERATOR_SEED

    baseline = pd.read_parquet(baseline_path)
    measurements = build_regime_change_dataset(
        baseline,
        params,
        days=SCENARIO_DAYS,
        consumption_multiplier=CONSUMPTION_MULTIPLIER,
        morning_shift_hours=MORNING_SHIFT_HOURS,
        evening_peak_multiplier=EVENING_PEAK_MULTIPLIER,
        night_usage_share=NIGHT_USAGE_SHARE,
    )
    scenario_start = pd.Timestamp(params["generator"]["start_time"]).tz_convert("UTC")
    scenario_start += pd.Timedelta(days=int(params["generator"]["days"]))
    scenario_end = scenario_start + pd.Timedelta(days=SCENARIO_DAYS)
    grid = resample_to_grid(measurements)
    incumbents, incumbent_metadata = _load_incumbents(cache_dir)
    errors = _build_scenario_errors(grid, incumbents, scenario_start, scenario_end)
    reference_mae = float(incumbents["6h"].metadata["val_mae"])
    timeline, trigger_at, threshold_mae, maturation = _trigger_timeline(
        errors,
        scenario_start=scenario_start,
        scenario_end=scenario_end,
        params=params,
        reference_mae=reference_mae,
    )

    trigger_config = RetrainPolicyConfig.from_params(params)
    # Retain the 21-day trigger experiment byte for byte. A late trigger may
    # require more observations to mature the full 14-day comparison.
    followup_days = 0
    candidate = {"status": "not_run_no_trigger"}
    if trigger_at is not None:
        extra = trigger_at + pd.Timedelta(days=16) - scenario_end
        followup_days = max(0, math.ceil(extra / pd.Timedelta(days=1)))
        if followup_days:
            extended = dict(
                params,
                generator=dict(
                    params["generator"],
                    days=params["generator"]["days"] + SCENARIO_DAYS,
                    seed=GENERATOR_SEED + 1,
                ),
            )
            followup = build_regime_change_dataset(
                measurements,
                extended,
                days=followup_days,
                consumption_multiplier=CONSUMPTION_MULTIPLIER,
                morning_shift_hours=MORNING_SHIFT_HOURS,
                evening_peak_multiplier=EVENING_PEAK_MULTIPLIER,
                night_usage_share=NIGHT_USAGE_SHARE,
            )
            grid = resample_to_grid(followup)
        try:
            candidate = _train_and_evaluate_candidate(
                grid=grid,
                incumbents=incumbents,
                params=params,
                trigger_at=trigger_at,
                scenario_end=scenario_end + pd.Timedelta(days=followup_days),
            )
        except ValueError as exc:
            if "No forecast candidate satisfies" not in str(exc):
                raise
            candidate = {"status": "rejected_on_validation", "reason": str(exc)}
    report: dict[str, Any] = {
        "experiment": "fresh_development_regime_change_retraining_check",
        "generated_at_utc": datetime.now(timezone.utc),
        "incumbent_source": {
            "path": str(cache_dir),
            "versions": "repository-local serving-cache v1 bundles",
            "mlflow_champion_consulted": False,
            "threshold_reference": "cached 6h bundle validation MAE",
            "not_equivalent_to_prior_isolated_stack_v3": True,
        },
        "scenario": {
            "start": scenario_start,
            "end_exclusive": scenario_end,
            "days": SCENARIO_DAYS,
            "generator_seed": GENERATOR_SEED,
            "segment_seed": GENERATOR_SEED + 1,
            "consumption_multiplier": CONSUMPTION_MULTIPLIER,
            "morning_shift_hours": MORNING_SHIFT_HOURS,
            "evening_peak_multiplier": EVENING_PEAK_MULTIPLIER,
            "night_usage_share": NIGHT_USAGE_SHARE,
            "grid_rows": len(grid),
        },
        "incumbents": incumbent_metadata,
        "trigger": {
            "metric": "mae_6h_rolling",
            "reference_mae_6h_pp": reference_mae,
            "threshold_mae_6h_pp": threshold_mae,
            "threshold_ratio": trigger_config.threshold_ratio,
            "threshold_abs_pp": trigger_config.threshold_abs_pp,
            "threshold_basis": (
                "configured policy applied to the local cached 6h model's validation MAE"
            ),
            "consecutive_checks_required": trigger_config.consecutive_checks,
            "window_hours": int(params["monitoring"]["mae_window_h"]),
            "minimum_samples": int(params["monitoring"]["mae_min_points"]),
            "trigger_fired": trigger_at is not None,
            "trigger_at": trigger_at,
            "daily_checks": timeline,
        },
        "24h_maturation": maturation,
        "candidate": candidate,
        "evaluation_only_followup_days": followup_days,
        "followup_seed": GENERATOR_SEED + 2 if followup_days else None,
        "isolation": {
            "worker_subprocess_executed": False,
            "mlflow_accessed": False,
            "mlflow_runs_or_registry_writes": False,
            "database_writes": False,
            "production_api_reload": False,
            "telegram_requests": False,
            "sealed_evaluation_used": False,
            "candidate_saved_or_promoted": False,
        },
    }
    return _json_safe(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/raw/historical_90d.parquet"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=Path("models/serving_cache"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/success/26_development_retraining_regime_change_20261211.json"),
    )
    args = parser.parse_args()
    report = run_experiment(
        baseline_path=args.baseline,
        params_path=args.params,
        cache_dir=args.cache_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out}; trigger_fired={report['trigger']['trigger_fired']}; "
        f"trigger_at={report['trigger']['trigger_at']}; "
        f"candidate={report['candidate']['status']}"
    )


if __name__ == "__main__":
    main()
