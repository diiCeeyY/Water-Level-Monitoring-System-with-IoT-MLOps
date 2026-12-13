"""Compare the incumbent 24h LightGBM with issue-time pump-response features."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.baselines import PersistenceBaseline, SeasonalNaiveBaseline
from wlm.models.bundle import ForecastBundle
from wlm.tank import load_tank_config
from wlm.training.split import apply_split, load_split_boundaries

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    ROOT / "reports" / "success" / "19_development_24h_pump_response_protocol_20261210.json"
)
OUTPUT_PATH = (
    ROOT / "reports" / "success" / "20_development_24h_pump_response_comparison_20261210.json"
)
HISTORICAL_PATH = ROOT / "data" / "raw" / "historical_90d.parquet"
INCUMBENT_DIR = ROOT / "models" / "serving_cache" / "wlm-forecast-24h"
PARAMS_PATH = ROOT / "params.yaml"
TANK_PATH = ROOT / "config" / "tank.yaml"
HORIZON_COL = "target_level_24h"
LOW_LEVEL_LIMIT = 40.0
REFILL_RISE_PP = 5.0
REFILL_LOOKBACK_STEPS = 24
HORIZON_STEPS = 96
GRID_STEP = pd.Timedelta(minutes=15)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_pump_response_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add elapsed current pump-run time and level rise since that run began."""
    required = {"device_id", "time", "level", "pump_frac_now"}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"features are missing columns: {', '.join(sorted(missing))}")

    result = features.copy()
    duration = pd.Series(0.0, index=result.index, dtype=float)
    level_change = pd.Series(0.0, index=result.index, dtype=float)

    for indices in result.groupby("device_id", sort=False).groups.values():
        group = result.loc[indices].sort_values("time", kind="stable")
        pump = group["pump_frac_now"].to_numpy(dtype=float)
        level = group["level"].to_numpy(dtype=float)
        group_duration = np.full(len(group), np.nan, dtype=float)
        group_change = np.full(len(group), np.nan, dtype=float)
        active_run_start: int | None = None

        for index, pump_fraction in enumerate(pump):
            if not np.isfinite(pump_fraction):
                active_run_start = None
                continue
            if pump_fraction <= 0:
                active_run_start = None
                group_duration[index] = 0.0
                group_change[index] = 0.0
                continue

            if active_run_start is None:
                active_run_start = index
            group_duration[index] = (index - active_run_start) * GRID_STEP.total_seconds() / 3600
            start_level = level[active_run_start]
            if np.isfinite(level[index]) and np.isfinite(start_level):
                group_change[index] = level[index] - start_level

        duration.loc[group.index] = group_duration
        level_change.loc[group.index] = group_change

    result["pump_on_duration_h"] = duration
    result["level_change_since_pump_on_pp"] = level_change
    return result


def refill_proxy_labels(grid: pd.DataFrame, issue_times: pd.Series) -> np.ndarray:
    """Label future pump-associated rises for post-hoc subgroup analysis only."""
    ordered = grid.sort_values(["device_id", "time"], kind="stable").reset_index(drop=True)
    if ordered["device_id"].nunique() != 1:
        raise ValueError("the refill proxy currently requires one device per evaluation")
    times = pd.DatetimeIndex(ordered["time"])
    levels = ordered["level"].to_numpy(dtype=float)
    pump = ordered["pump_frac"].to_numpy(dtype=float)
    refill_event = np.zeros(len(ordered), dtype=bool)

    for end_index in range(1, len(ordered)):
        if not np.isfinite(levels[end_index]):
            continue
        start = max(0, end_index - REFILL_LOOKBACK_STEPS)
        for pump_index in range(start, end_index):
            if (
                np.isfinite(pump[pump_index])
                and pump[pump_index] > 0
                and np.isfinite(levels[pump_index])
                and levels[end_index] - levels[pump_index] >= REFILL_RISE_PP
            ):
                refill_event[end_index] = True
                break

    cumulative = np.concatenate(([0], np.cumsum(refill_event, dtype=np.int64)))
    issue_positions = times.get_indexer(pd.DatetimeIndex(issue_times))
    if (issue_positions < 0).any():
        raise ValueError("every evaluation issue time must be on the feature grid")

    labels = np.zeros(len(issue_positions), dtype=bool)
    for offset, issue_position in enumerate(issue_positions):
        future_end = min(issue_position + HORIZON_STEPS, len(ordered) - 1)
        labels[offset] = cumulative[future_end + 1] - cumulative[issue_position + 1] > 0
    return labels


def metric_summary(
    targets: np.ndarray,
    predictions: np.ndarray,
    current_levels: np.ndarray,
) -> dict[str, Any]:
    valid = np.isfinite(targets) & np.isfinite(predictions)
    if not valid.any():
        raise ValueError("no finite target/prediction pairs are available")

    errors = predictions[valid] - targets[valid]
    low_level = valid & np.isfinite(current_levels) & (current_levels < LOW_LEVEL_LIMIT)
    return {
        "n": int(valid.sum()),
        "mae_pp": float(np.mean(np.abs(errors))),
        "signed_bias_pp": float(np.mean(errors)),
        "low_level_n": int(low_level.sum()),
        "low_level_mae_pp": (
            float(np.mean(np.abs(predictions[low_level] - targets[low_level])))
            if low_level.any()
            else None
        ),
    }


def _expected_model_params(protocol: dict[str, Any]) -> dict[str, Any]:
    return protocol["incumbent"]["lightgbm_parameters"]


def _verify_incumbent(bundle: ForecastBundle, protocol: dict[str, Any]) -> None:
    incumbent = protocol["incumbent"]
    if bundle.model_name != incumbent["model_name"] or bundle.horizon != "24h":
        raise ValueError("The local serving-cache bundle is not the expected 24h model.")
    if bundle.feature_set_hash != incumbent["feature_set_sha256_prefix"]:
        raise ValueError("The incumbent feature-list hash differs from the frozen protocol.")
    if len(bundle.feature_cols) != incumbent["feature_count"]:
        raise ValueError("The incumbent feature count differs from the frozen protocol.")
    params = bundle.model.get_params()
    for key, expected in _expected_model_params(protocol).items():
        actual = params.get(key)
        if isinstance(expected, float):
            if actual is None or not np.isclose(float(actual), expected):
                raise ValueError(f"Incumbent LightGBM parameter {key} has changed.")
        elif actual != expected:
            raise ValueError(f"Incumbent LightGBM parameter {key} has changed.")


def _generate_fresh_scenario(
    protocol: dict[str, Any],
    historical: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    generation = protocol["evaluation"]["data_generation"]
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    generator_params = dict(params["generator"])
    generator_params.update(
        {
            "seed": int(generation["scenario_seed"]),
            "start_time": generation["start_time"],
            "days": int(generation["days"]),
            "event_catalogue": {},
            "split": {
                "names": ["evaluation"],
                "days": [int(generation["days"])],
            },
        }
    )
    valid = historical.loc[
        historical["sensor_ok"].fillna(False).astype(bool)
        & pd.to_numeric(historical["level_pct"], errors="coerce").between(0, 100)
    ]
    if valid.empty:
        raise ValueError("the historical baseline has no valid initial level")
    initial_level = float(valid.iloc[-1]["level_pct"])
    generator_params["initial_level_pct"] = initial_level

    generated, events = generate_dataset(generator_params, load_tank_config(TANK_PATH))
    if not events.empty:
        raise ValueError("fresh evaluation scenario unexpectedly contains injected events.")
    generated["ts"] = pd.to_datetime(generated["ts"], utc=True, errors="raise")
    scenario_start = pd.Timestamp(generation["start_time"])
    if scenario_start.tzinfo is None:
        raise ValueError("scenario start must be timezone-aware")
    scenario_start = scenario_start.tz_convert("UTC")
    if generated["ts"].min() != scenario_start:
        raise ValueError("generated scenario start does not match the frozen protocol.")
    if generated["ts"].max() >= scenario_start + pd.Timedelta(days=int(generation["days"])):
        raise ValueError("generated scenario extends beyond the frozen 21-day period.")
    generated["ts"] = generated["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    canonical = generated.sort_values(["device_id", "ts"], kind="stable").to_csv(
        index=False,
        lineterminator="\n",
    )
    metadata = {
        "scenario_seed": int(generation["scenario_seed"]),
        "start_time": scenario_start.isoformat(),
        "days": int(generation["days"]),
        "initial_level_pct": initial_level,
        "measurement_rows": len(generated),
        "events": len(events),
        "measurements_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }
    return generated, metadata


def _fold_metrics(
    *,
    fold: dict[str, Any],
    features: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    refill_labels: np.ndarray,
) -> dict[str, Any]:
    times = features["time"]
    start = pd.Timestamp(fold["start"])
    end = pd.Timestamp(fold["end_exclusive"])
    selected = times.ge(start) & times.lt(end) & features[HORIZON_COL].notna()
    frame = features.loc[selected].copy()
    if frame.empty:
        raise ValueError(f"evaluation fold {fold['fold']} contains no eligible forecasts")

    selected_positions = np.flatnonzero(selected.to_numpy())
    targets = frame[HORIZON_COL].to_numpy(dtype=float)
    levels = frame["level"].to_numpy(dtype=float)
    fold_predictions = {name: values[selected_positions] for name, values in predictions.items()}
    if any(len(values) != len(frame) for values in fold_predictions.values()):
        raise ValueError("model and baseline predictions are not aligned to evaluation rows")

    model_metrics = {
        name: metric_summary(targets, values, levels) for name, values in fold_predictions.items()
    }
    naive_names = ("persistence", "seasonal_naive_24h")
    best_naive_name = min(naive_names, key=lambda name: model_metrics[name]["mae_pp"])
    best_naive_mae = model_metrics[best_naive_name]["mae_pp"]
    refill_mask = refill_labels[selected_positions]
    subgroup_metrics = {}
    for label, group_mask in (
        ("refill_proxy", refill_mask),
        ("no_refill_proxy", ~refill_mask),
    ):
        subgroup_metrics[label] = {
            "n": int(group_mask.sum()),
            "models": (
                {
                    name: metric_summary(
                        targets[group_mask],
                        values[group_mask],
                        levels[group_mask],
                    )
                    for name, values in fold_predictions.items()
                }
                if group_mask.any()
                else {}
            ),
        }

    incumbent = model_metrics["incumbent"]
    candidate = model_metrics["pump_response_candidate"]
    gates = {
        "candidate_mae_below_best_naive": candidate["mae_pp"] < best_naive_mae,
        "candidate_bias_within_3pp": abs(candidate["signed_bias_pp"]) <= 3.0,
        "candidate_low_level_mae_not_worse": (
            candidate["low_level_mae_pp"] is not None
            and incumbent["low_level_mae_pp"] is not None
            and candidate["low_level_mae_pp"] <= incumbent["low_level_mae_pp"]
        ),
        "candidate_mae_below_incumbent": candidate["mae_pp"] < incumbent["mae_pp"],
    }
    gates["all_pass"] = all(gates.values())
    return {
        "fold": fold["fold"],
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "forecast_origins": len(frame),
        "models": model_metrics,
        "best_naive_model": best_naive_name,
        "best_naive_mae_pp": best_naive_mae,
        "refill_proxy_breakdown": subgroup_metrics,
        "acceptance_gates": gates,
    }


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite result report {OUTPUT_PATH}.")
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    if protocol["status"] != "frozen_before_evaluation":
        raise ValueError("The evaluation protocol is not frozen.")
    if sha256_file(HISTORICAL_PATH) != protocol["training"]["data_sha256"]:
        raise ValueError("Historical training data hash differs from the frozen protocol.")
    if sha256_file(INCUMBENT_DIR / "model.joblib") != protocol["incumbent"]["artifact_sha256"]:
        raise ValueError("Incumbent model artifact hash differs from the frozen protocol.")

    incumbent = ForecastBundle.load(INCUMBENT_DIR)
    _verify_incumbent(incumbent, protocol)
    historical = pd.read_parquet(HISTORICAL_PATH)
    history_grid = resample_to_grid(historical)
    history_features = build_forecasting_features(history_grid, profile=incumbent.profile)

    boundaries = load_split_boundaries(PARAMS_PATH)
    train, validation, historical_test = apply_split(
        history_features,
        boundaries,
        horizon_col=HORIZON_COL,
    )
    training_rows = (
        pd.concat([train, validation], axis=0)
        .sort_values(["device_id", "time"], kind="stable")
        .copy()
    )
    if len(training_rows) != protocol["training"]["expected_training_rows"]:
        raise ValueError("Incumbent training-row count differs from the frozen protocol.")
    if training_rows["time"].min().isoformat() != protocol["training"][
        "train_and_validation_issue_start"
    ].replace("Z", "+00:00"):
        raise ValueError("Incumbent training start differs from the frozen protocol.")
    if training_rows["time"].max() >= pd.Timestamp(
        protocol["training"]["train_and_validation_issue_end_exclusive"]
    ):
        raise ValueError("Incumbent training rows extend beyond the frozen protocol.")

    historical_predictions = incumbent.predict(historical_test)
    historical_actual = historical_test[HORIZON_COL].to_numpy(dtype=float)
    historical_valid = np.isfinite(historical_actual) & np.isfinite(historical_predictions)
    historical_test_mae = float(
        np.mean(
            np.abs(historical_predictions[historical_valid] - historical_actual[historical_valid])
        )
    )
    recorded_test_mae = float(incumbent.metadata["test_mae"])
    if abs(historical_test_mae - recorded_test_mae) > 0.01:
        raise ValueError("Incumbent bundle no longer reproduces its recorded test MAE.")

    candidate_base_features = add_pump_response_features(history_features)
    candidate_training_rows = candidate_base_features.loc[training_rows.index]
    candidate_features = incumbent.feature_cols + [
        "pump_on_duration_h",
        "level_change_since_pump_on_pp",
    ]
    if len(candidate_features) != len(incumbent.feature_cols) + 2:
        raise ValueError("Candidate feature count does not match the frozen protocol.")
    model_params = incumbent.model.get_params()
    candidate_model = lgb.LGBMRegressor(**model_params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        candidate_model.fit(
            candidate_training_rows[candidate_features].to_numpy(dtype=float),
            training_rows[HORIZON_COL].to_numpy(dtype=float),
        )

    scenario, scenario_metadata = _generate_fresh_scenario(protocol, historical)
    combined_raw = pd.concat([historical, scenario], ignore_index=True)
    combined_raw["ts"] = pd.to_datetime(combined_raw["ts"], utc=True, errors="raise")
    if combined_raw["ts"].duplicated().any():
        raise ValueError("Historical and fresh scenario measurements overlap.")
    combined_grid = resample_to_grid(combined_raw)
    evaluation_features = build_forecasting_features(
        combined_grid,
        profile=incumbent.profile,
    )
    evaluation_candidate_features = add_pump_response_features(evaluation_features)

    predictions = {
        "incumbent": incumbent.predict(evaluation_features),
        "pump_response_candidate": np.clip(
            candidate_model.predict(
                evaluation_candidate_features[candidate_features].to_numpy(dtype=float)
            ),
            0.0,
            100.0,
        ),
        "persistence": PersistenceBaseline().predict(evaluation_features),
        "seasonal_naive_24h": SeasonalNaiveBaseline(horizon_h=24).predict(evaluation_features),
    }
    all_fold_rows = pd.concat(
        [
            evaluation_features.loc[
                evaluation_features["time"].ge(pd.Timestamp(fold["start"]))
                & evaluation_features["time"].lt(pd.Timestamp(fold["end_exclusive"]))
            ]
            for fold in protocol["evaluation"]["issue_time_folds"]
        ],
        axis=0,
    )
    refill_labels = refill_proxy_labels(combined_grid, all_fold_rows["time"])

    fold_results = []
    for fold in protocol["evaluation"]["issue_time_folds"]:
        fold_results.append(
            _fold_metrics(
                fold=fold,
                features=evaluation_features,
                predictions=predictions,
                refill_labels=_labels_aligned_to_features(
                    evaluation_features,
                    all_fold_rows,
                    refill_labels,
                ),
            )
        )
    all_folds_pass = all(fold["acceptance_gates"]["all_pass"] for fold in fold_results)
    report = {
        "schema_version": 1,
        "evaluation_type": protocol["evaluation_type"],
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "incumbent_model_sha256": sha256_file(INCUMBENT_DIR / "model.joblib"),
        "training_data_sha256": sha256_file(HISTORICAL_PATH),
        "scenario": scenario_metadata,
        "incumbent_historical_reproduction": {
            "test_rows": int(historical_valid.sum()),
            "recorded_test_mae_pp": recorded_test_mae,
            "reproduced_test_mae_pp": historical_test_mae,
            "absolute_difference_pp": abs(historical_test_mae - recorded_test_mae),
        },
        "training": {
            "training_rows": len(training_rows),
            "training_start": training_rows["time"].min().isoformat(),
            "training_end_exclusive": (training_rows["time"].max() + GRID_STEP).isoformat(),
            "candidate_feature_count": len(candidate_features),
            "added_features": candidate_features[-2:],
            "lightgbm_parameters": {
                key: model_params[key] for key in _expected_model_params(protocol)
            },
            "calibration_applied": False,
        },
        "folds": fold_results,
        "decision": {
            "all_folds_pass": all_folds_pass,
            "feature_hypothesis_supported": all_folds_pass,
            "warning_benchmark_changed": False,
            "production_change": False,
            "sealed_data_access": False,
            "mlflow_logging_enabled": False,
            "recommendation": (
                "The candidate meets every predeclared fold-level criterion. "
                "It remains a development candidate; replay it through the frozen "
                "forecast-ETA warning policy on fresh scenarios before any production decision."
                if all_folds_pass
                else (
                    "The candidate fails one or more predeclared fold-level criteria. "
                    "Keep the incumbent and warning benchmark unchanged; do not tune on "
                    "these evaluation folds."
                )
            ),
        },
        "source_hashes": {
            "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
            "historical_data_sha256": sha256_file(HISTORICAL_PATH),
            "incumbent_bundle_model_sha256": sha256_file(INCUMBENT_DIR / "model.joblib"),
            "incumbent_bundle_feature_list_sha256": sha256_file(
                INCUMBENT_DIR / "feature_list.json"
            ),
            "forecasting_features_source_sha256": sha256_file(
                ROOT / "src" / "wlm" / "features" / "forecasting.py"
            ),
            "grid_source_sha256": sha256_file(ROOT / "src" / "wlm" / "features" / "grid.py"),
            "generator_source_sha256": sha256_file(ROOT / "src" / "wlm" / "data" / "generator.py"),
            "tank_config_sha256": sha256_file(TANK_PATH),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "scenario": scenario_metadata,
                "all_folds_pass": all_folds_pass,
                "folds": fold_results,
                "decision": report["decision"],
            },
            indent=2,
            allow_nan=False,
        )
    )


def _labels_aligned_to_features(
    all_features: pd.DataFrame,
    fold_rows: pd.DataFrame,
    fold_labels: np.ndarray,
) -> np.ndarray:
    label_by_time = dict(zip(fold_rows["time"], fold_labels))
    return np.asarray(
        [label_by_time.get(timestamp, False) for timestamp in all_features["time"]],
        dtype=bool,
    )


if __name__ == "__main__":
    main()
