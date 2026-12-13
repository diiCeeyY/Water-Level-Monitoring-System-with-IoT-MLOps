"""Training pipeline for 6 h and 24 h water-level forecasters.

Trains Ridge and LightGBM for each horizon, evaluates against baselines,
and optionally logs everything to MLflow.

Entry point (command-line)
--------------------------
python -m wlm.training.train_forecast --params params.yaml [--horizon 6h|24h|both]

The script reads the 90-day Parquet file, builds features, splits into
train/val/test (chronological), trains all models, prints a comparison
table, and optionally registers the best LightGBM as a challenger.

MLflow logging is enabled when MLFLOW_TRACKING_URI is set in the
environment or via --mlflow-uri.  If MLflow is unreachable the training
still runs; a warning is printed and no run is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wlm.features.forecasting import build_forecasting_features, fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.baselines import (
    PersistenceBaseline,
    RateExtrapolationBaseline,
    SeasonalNaiveBaseline,
)
from wlm.models.bundle import blend_forecast, compute_feature_set_hash
from wlm.models.refill import RefillForecast
from wlm.monitoring.drift import DRIFT_FEATURES
from wlm.tank import load_tank_config
from wlm.training.evaluate import compute_metrics
from wlm.training.sealed import ensure_not_sealed_training_data
from wlm.training.split import SplitBoundaries, apply_split, load_split_boundaries

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HORIZONS: dict[str, int] = {"6h": 24, "24h": 96}  # horizon → grid steps

# Feature columns fed to Ridge / LightGBM (all lag/rolling/calendar columns)
# Target and ID columns are excluded automatically in _get_feature_columns().
NON_FEATURE_COLS = frozenset(
    {
        "device_id",
        "time",
        "volume_l",
        "pump_frac",
        "valid_frac",
        "valid_count",
        "message_count",
        "target_level_6h",
        "target_level_24h",
    }
)

# LightGBM default hyper-parameters (PROJECT_GUIDE §13.4)
LGBM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 800,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "early_stopping_rounds": 50,
    "verbose": -1,
    "n_jobs": 1,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_feature_columns(features: pd.DataFrame) -> list[str]:
    """Return ordered list of input feature column names (excludes targets/ids)."""
    return [c for c in features.columns if c not in NON_FEATURE_COLS]


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _data_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _feature_set_hash(feature_cols: list[str]) -> str:
    return compute_feature_set_hash(feature_cols)


def _validation_predictions(model: Any, features: np.ndarray) -> np.ndarray:
    predictions = getattr(model, "validation_predictions_", None)
    if predictions is None:
        return model.predict(features)
    return np.asarray(predictions, dtype=float)


# ---------------------------------------------------------------------------
# Ridge training
# ---------------------------------------------------------------------------


def train_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Pipeline:
    """Choose Ridge alpha on validation, then refit on train + validation.

    ``validation_predictions_`` retains predictions from the selected model
    fitted on training data only, before the final train + validation refit.
    """
    best_alpha: float = 1.0
    best_mae: float = float("inf")
    best_val_predictions: np.ndarray | None = None

    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        mae = float(np.mean(np.abs(y_val - preds)))
        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha
            best_val_predictions = preds.copy()

    # Refit with best alpha on train+val combined
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=best_alpha)),
        ]
    )
    pipe.fit(
        np.vstack([X_train, X_val]),
        np.concatenate([y_train, y_val]),
    )
    if best_val_predictions is None:
        raise RuntimeError("Ridge validation produced no finite model selection result.")
    pipe._best_alpha = best_alpha  # type: ignore[attr-defined]
    pipe.validation_predictions_ = best_val_predictions
    return pipe


# ---------------------------------------------------------------------------
# LightGBM training
# ---------------------------------------------------------------------------


def train_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    objective: str = "regression",
    n_trials: int = 20,
    mlflow_parent_run_id: str | None = None,
) -> Any:
    """Train LightGBM with a small random search and early stopping on val.

    Parameters
    ----------
    objective:            'regression' (L2) or 'regression_l1' (MAE).
    n_trials:             Number of random hyper-parameter combinations to try.
    mlflow_parent_run_id: If provided, log each trial as a nested MLflow child run.

    Returns
    -------
    Fitted LGBMRegressor with the best hyper-parameters found. The returned
    model retains ``validation_predictions_`` from its train-only fit.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("lightgbm is required for training. Run: pip install lightgbm") from exc

    rng = np.random.default_rng(42)
    best_model = None
    best_val_mae: float = float("inf")
    best_params: dict[str, Any] = {}
    best_val_predictions: np.ndarray | None = None

    # Param search space
    search_space: dict[str, Any] = {
        "num_leaves": [15, 31, 63],
        "min_child_samples": [20, 40, 80],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "learning_rate": [0.01, 0.03, 0.05],
        "reg_alpha": [0.0, 0.1, 1.0],
        "reg_lambda": [0.0, 0.1, 1.0],
    }

    for trial_idx in range(n_trials):
        trial_params = {k: rng.choice(v).item() for k, v in search_space.items()}
        params = {**LGBM_DEFAULTS, **trial_params, "objective": objective}

        model = lgb.LGBMRegressor(
            **{k: v for k, v in params.items() if k != "early_stopping_rounds"}
        )
        model.set_params(n_estimators=800, early_stopping_rounds=50)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
            )

        preds = model.predict(X_val)
        val_mae = float(np.mean(np.abs(y_val - preds)))

        # Log nested MLflow trial run if requested
        if mlflow_parent_run_id is not None:
            _log_trial_to_mlflow(trial_idx, trial_params, val_mae, mlflow_parent_run_id)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model = model
            best_params = trial_params
            best_val_predictions = preds.copy()

    # Refit best params on train+val combined (fixed n_estimators from early stopping)
    if best_model is not None:
        best_n_iter = getattr(best_model, "best_iteration_", best_model.n_estimators)
        final_params = {
            **LGBM_DEFAULTS,
            **best_params,
            "objective": objective,
            "n_estimators": best_n_iter,
        }
        final_params.pop("early_stopping_rounds", None)

        final_model = lgb.LGBMRegressor(**{k: v for k, v in final_params.items()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(
                np.vstack([X_train, X_val]),
                np.concatenate([y_train, y_val]),
            )
        if best_val_predictions is None:
            raise RuntimeError("LightGBM validation produced no finite model selection result.")
        final_model._best_params = best_params  # type: ignore[attr-defined]
        final_model.validation_predictions_ = best_val_predictions
        return final_model

    return best_model


def _log_trial_to_mlflow(
    trial_idx: int,
    params: dict[str, Any],
    val_mae: float,
    parent_run_id: str,
) -> None:
    """Log a single random-search trial as a nested child run."""
    try:
        import mlflow

        with mlflow.start_run(run_name=f"trial_{trial_idx:03d}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("val_mae", val_mae)
    except Exception as exc:
        logger.warning("Could not log MLflow search trial %d: %s", trial_idx, exc)


# ---------------------------------------------------------------------------
# Main training function for one horizon
# ---------------------------------------------------------------------------


def select_forecast(
    validation_predictions: dict[str, np.ndarray],
    actual: np.ndarray,
    level: np.ndarray,
    baseline_mae: float,
    *,
    normal_mask: np.ndarray | None = None,
    low_level_baseline_mae: float | None = None,
    max_bias: float = 2.0,
    max_abs_pooled_bias: float = 2.0,
) -> tuple[str, float]:
    """Select a candidate meeting validation bias and MAE constraints."""
    actual = np.asarray(actual, dtype=float)
    level = np.asarray(level, dtype=float)
    normal = (
        np.ones(len(actual), dtype=bool)
        if normal_mask is None
        else np.asarray(normal_mask, dtype=bool)
    )
    low_level = level < 40.0
    if not (len(actual) == len(level) == len(normal)):
        raise ValueError("Forecast selection arrays and masks must have matching lengths.")

    feasible = []
    raw = []
    for name, pred in validation_predictions.items():
        pred = np.asarray(pred, dtype=float)
        if len(pred) != len(actual) or not np.isfinite(pred).all():
            continue
        raw_mae = float(np.mean(np.abs(pred - actual)))
        raw.append((raw_mae, name))
        for weight in (i / 20 for i in range(20)):
            blended = blend_forecast(pred, level, weight)
            pooled_bias = float(np.mean(blended - actual))
            normal_bias = float(np.mean(blended[normal] - actual[normal])) if normal.any() else 0.0
            mae = float(np.mean(np.abs(blended - actual)))
            if (
                abs(pooled_bias) > max_abs_pooled_bias
                or abs(normal_bias) > max_bias
                or mae >= baseline_mae
            ):
                continue
            if low_level_baseline_mae is not None and low_level.any():
                low_mae = float(np.mean(np.abs(blended[low_level] - actual[low_level])))
                if low_mae > low_level_baseline_mae:
                    continue
            feasible.append((mae, weight, name))
    if feasible:
        _, weight, name = min(feasible)
        return name, weight
    if not raw:
        raise ValueError("No model produced finite validation predictions.")
    raise ValueError(
        "No forecast candidate satisfies validation bias, MAE, and low-level baseline constraints."
    )


def train_one_horizon(
    features: pd.DataFrame,
    horizon: str,
    *,
    params: dict[str, Any],
    profile: pd.DataFrame | None = None,
    mlflow_run=None,
    n_lgbm_trials: int = 20,
    boundaries: SplitBoundaries | None = None,
    purge_split_boundaries: bool = True,
    events: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train all models for one horizon; return a results dict.

    Parameters
    ----------
    features:  Full feature DataFrame with both target columns.
    horizon:   '6h' or '24h'.
    params:    Loaded params.yaml dict.
    mlflow_run: Active MLflow run object (or None).
    n_lgbm_trials: Number of LightGBM random-search trials.
    boundaries: Optional chronological boundaries; defaults to params.yaml.
    purge_split_boundaries: Exclude samples whose future targets cross a split.

    Returns
    -------
    Dict with keys: 'horizon', 'feature_cols', 'train_metrics',
    'val_metrics', 'test_metrics', 'comparison_table', 'best_model',
    'best_model_name', 'feature_importance'.
    """
    horizon_col = f"target_level_{horizon}"
    h_steps = HORIZONS[horizon]
    h_hours = h_steps * 0.25  # hours

    logger.info("=== Training horizon %s ===", horizon)

    # --- Split ---
    split_boundaries = boundaries or load_split_boundaries()
    train_df, val_df, test_df = apply_split(
        features,
        split_boundaries,
        horizon_col=horizon_col,
        horizon_steps=h_steps if purge_split_boundaries else 0,
    )
    logger.info(
        "Split sizes — train: %d, val: %d, test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    # --- Feature columns ---
    feature_cols = _get_feature_columns(features)

    def _arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = df[feature_cols].to_numpy(dtype=float)
        y = df[horizon_col].to_numpy(dtype=float)
        return X, y

    X_tr, y_tr = _arrays(train_df)
    X_va, y_va = _arrays(val_df)
    X_te, y_te = _arrays(test_df)

    # --- Baselines ---
    b1 = PersistenceBaseline()
    b2 = SeasonalNaiveBaseline(horizon_h=h_hours)
    b3 = RateExtrapolationBaseline(horizon_h=h_hours)
    b3.fit(train_df)

    baseline_preds_val: dict[str, np.ndarray] = {
        "persistence": b1.predict(val_df),
        "seasonal_naive": b2.predict(val_df),
        "rate_extrap": b3.predict(val_df),
    }
    baseline_preds_test: dict[str, np.ndarray] = {
        "persistence": b1.predict(test_df),
        "seasonal_naive": b2.predict(test_df),
        "rate_extrap": b3.predict(test_df),
    }

    # Best naive MAE on validation (for skill computation)
    naive_maes_val = {
        name: float(np.nanmean(np.abs(pred - y_va)))
        for name, pred in baseline_preds_val.items()
        if name != "rate_extrap"  # B3 is informational only
    }
    best_naive_mae_val = min(naive_maes_val.values()) if naive_maes_val else None
    best_naive_name_val = (
        min(naive_maes_val, key=naive_maes_val.get) if naive_maes_val else "persistence"
    )
    low_level_val = val_df["level"].to_numpy(dtype=float) < 40.0
    low_level_baseline_mae = None
    if low_level_val.any():
        low_level_baseline_mae = min(
            float(np.mean(np.abs(pred[low_level_val] - y_va[low_level_val])))
            for name, pred in baseline_preds_val.items()
            if name in {"persistence", "seasonal_naive"}
        )
    normal_val = np.ones(len(val_df), dtype=bool)
    normal_test = np.ones(len(test_df), dtype=bool)
    normal_bias_available = events is not None and not events.empty
    if events is not None and not events.empty:
        event_starts = pd.to_datetime(events["start_time"], utc=True)
        event_ends = pd.to_datetime(events["end_time"], utc=True) + pd.Timedelta(hours=6)
        outages = events["event_type"].eq("supply_outage").to_numpy()
        val_targets = pd.to_datetime(val_df["time"], utc=True) + pd.Timedelta(hours=h_hours)
        test_targets = pd.to_datetime(test_df["time"], utc=True) + pd.Timedelta(hours=h_hours)
        for start, end in zip(event_starts[outages], event_ends[outages], strict=True):
            normal_val &= ~val_targets.between(start, end, inclusive="both").to_numpy()
            normal_test &= ~test_targets.between(start, end, inclusive="both").to_numpy()

    # --- Ridge ---
    logger.info("Training Ridge …")
    ridge_pipe = train_ridge(X_tr, y_tr, X_va, y_va)

    # --- LightGBM (L2 and L1) ---
    logger.info("Training LightGBM L2 (%d trials) …", n_lgbm_trials)
    parent_run_id = mlflow_run.info.run_id if mlflow_run is not None else None
    lgbm_l2 = train_lgbm(
        X_tr,
        y_tr,
        X_va,
        y_va,
        objective="regression",
        n_trials=n_lgbm_trials,
        mlflow_parent_run_id=parent_run_id,
    )

    logger.info("Training LightGBM L1 (%d trials) …", n_lgbm_trials)
    lgbm_l1 = train_lgbm(
        X_tr,
        y_tr,
        X_va,
        y_va,
        objective="regression_l1",
        n_trials=n_lgbm_trials,
        mlflow_parent_run_id=parent_run_id,
    )

    # --- Collect predictions ---
    all_models = {
        "persistence": (
            baseline_preds_val["persistence"],
            baseline_preds_test["persistence"],
        ),
        "seasonal_naive": (
            baseline_preds_val["seasonal_naive"],
            baseline_preds_test["seasonal_naive"],
        ),
        "rate_extrap": (
            baseline_preds_val["rate_extrap"],
            baseline_preds_test["rate_extrap"],
        ),
        "ridge": (
            _validation_predictions(ridge_pipe, X_va),
            ridge_pipe.predict(X_te),
        ),
        "lgbm_l2": (
            _validation_predictions(lgbm_l2, X_va) if lgbm_l2 else np.full(len(y_va), np.nan),
            lgbm_l2.predict(X_te) if lgbm_l2 else np.full(len(y_te), np.nan),
        ),
        "lgbm_l1": (
            _validation_predictions(lgbm_l1, X_va) if lgbm_l1 else np.full(len(y_va), np.nan),
            lgbm_l1.predict(X_te) if lgbm_l1 else np.full(len(y_te), np.nan),
        ),
    }

    ml_models = {"ridge": ridge_pipe, "lgbm_l2": lgbm_l2, "lgbm_l1": lgbm_l1}
    if f"expected_outflow_next{horizon}_L" in feature_cols and lgbm_l1 and lgbm_l2:
        refill = RefillForecast((lgbm_l1, lgbm_l2), feature_cols, horizon, load_tank_config())
        if horizon == "24h":
            refill.peak_quartiles = np.nanquantile(
                train_df.max_hourly_outflow_24h, [0.25, 0.5, 0.75]
            )
        calibrated = refill.calibrate(
            X_va, y_va, normal_val, low_level_baseline_mae, {"6h": 2.0, "24h": 3.0}[horizon]
        )
        if calibrated is not None:
            ml_models["refill"] = refill
            all_models["refill"] = (calibrated, refill.predict(X_te))

    # --- Metrics table ---
    rows = []
    for name, (pred_va, pred_te) in all_models.items():
        vm = compute_metrics(
            y_va, pred_va, val_df["level"].to_numpy(), naive_mae=best_naive_mae_val
        )
        tm = compute_metrics(y_te, pred_te, test_df["level"].to_numpy())
        rows.append(
            {
                "model": name,
                **{f"val_{k}": v for k, v in vm.items()},
                **{f"test_{k}": v for k, v in tm.items()},
            }
        )
    comparison = pd.DataFrame(rows).set_index("model")

    best_model_name, blend_weight = select_forecast(
        {name: all_models[name][0] for name in ml_models},
        y_va,
        val_df["level"].to_numpy(),
        best_naive_mae_val,
        normal_mask=normal_val,
        low_level_baseline_mae=low_level_baseline_mae,
        max_bias={"6h": 2.0, "24h": 3.0}[horizon],
    )
    best_model = ml_models[best_model_name]
    raw_val, raw_test = all_models[best_model_name]
    val_pred = blend_forecast(raw_val, val_df["level"].to_numpy(), blend_weight)
    test_pred = blend_forecast(raw_test, test_df["level"].to_numpy(), blend_weight)
    if blend_weight:
        for split, values in (
            ("val", compute_metrics(y_va, val_pred, val_df["level"], naive_mae=best_naive_mae_val)),
            ("test", compute_metrics(y_te, test_pred, test_df["level"])),
        ):
            for metric, value in values.items():
                comparison.loc[f"{best_model_name}_blend", f"{split}_{metric}"] = value
        logger.info("Validation selected persistence weight %.2f for %s", blend_weight, horizon)

    # --- Feature importance (LightGBM only) ---
    feat_importance: dict[str, float] = {}
    if "lgbm" in best_model_name and hasattr(best_model, "feature_importances_"):
        feat_importance = dict(zip(feature_cols, best_model.feature_importances_.tolist()))

    fit_rows = pd.concat([train_df, val_df])
    reference_columns = [column for column in DRIFT_FEATURES if column in train_df.columns]
    return {
        "horizon": horizon,
        "feature_cols": feature_cols,
        "training_window": {
            "first_origin": fit_rows.time.min().isoformat(),
            "reference_rows": len(train_df),
            "last_origin": fit_rows.time.max().isoformat(),
            "rows": len(fit_rows),
        },
        "reference_features": (
            train_df.loc[:, reference_columns].copy() if reference_columns else None
        ),
        "profile": profile,
        "best_model": best_model,
        "best_model_name": best_model_name,
        "comparison": comparison,
        "val_metrics": compute_metrics(
            y_va,
            val_pred,
            val_df["level"].to_numpy(),
            naive_mae=best_naive_mae_val,
        ),
        "test_metrics": compute_metrics(
            y_te,
            test_pred,
            test_df["level"].to_numpy(),
        ),
        "bias_blend_weight": blend_weight,
        "normal_bias_labels_available": normal_bias_available,
        "validation_normal_bias": float(np.mean((val_pred - y_va)[normal_val]))
        if normal_val.any() and normal_bias_available
        else 0.0,
        "test_normal_bias": float(np.mean((test_pred - y_te)[normal_test]))
        if normal_test.any() and normal_bias_available
        else 0.0,
        "validation_low_level_mae": float(
            np.mean(np.abs(val_pred[low_level_val] - y_va[low_level_val]))
        )
        if low_level_val.any()
        else None,
        "validation_low_level_baseline_mae": low_level_baseline_mae,
        "best_naive_name": best_naive_name_val,
        "best_naive_mae_val": best_naive_mae_val,
        "feature_importance": feat_importance,
    }


# ---------------------------------------------------------------------------
# MLflow logging helper
# ---------------------------------------------------------------------------


def log_to_mlflow(
    result: dict[str, Any],
    *,
    params_path: Path,
    data_path: Path,
    trigger: str = "manual",
) -> str | None:
    """Log training results to the active MLflow run or create one if needed."""
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow not installed — skipping run logging.")
        return None

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("wlm-forecast")

    horizon = result["horizon"]
    feature_cols = result["feature_cols"]

    try:
        active_run = mlflow.active_run()
        run_context = (
            nullcontext(active_run)
            if active_run is not None
            else mlflow.start_run(run_name=f"forecast-{horizon}-{trigger}")
        )
        with run_context as run:
            mlflow.set_tags(
                {
                    "git_commit": _git_commit(),
                    "data_sha256": _data_sha256(data_path),
                    "trigger": trigger,
                    "feature_set_hash": _feature_set_hash(feature_cols),
                    "horizon": horizon,
                    "best_model": result["best_model_name"],
                }
            )
            mlflow.log_params(
                {
                    "horizon": horizon,
                    "best_model": result["best_model_name"],
                    "n_features": len(feature_cols),
                    "best_naive": result.get("best_naive_name", "?"),
                    "bias_blend_weight": result.get("bias_blend_weight", 0.0),
                }
            )

            vm = result["val_metrics"]
            tm = result["test_metrics"]
            mlflow.log_metrics(
                {
                    "val_mae": vm["mae"],
                    "val_rmse": vm["rmse"],
                    "val_bias": vm["bias"],
                    "val_skill": vm["skill"] if not np.isnan(vm["skill"]) else -99,
                    "val_mae_low": vm["mae_low"] if not np.isnan(vm["mae_low"]) else -1,
                    "test_mae": tm["mae"],
                    "test_rmse": tm["rmse"],
                    "test_bias": tm["bias"],
                }
            )
            if result["normal_bias_labels_available"]:
                mlflow.log_metrics(
                    {
                        "val_normal_bias": result["validation_normal_bias"],
                        "test_normal_bias": result["test_normal_bias"],
                    }
                )
            mlflow.log_artifact(str(params_path))

            with tempfile.TemporaryDirectory(prefix=f"wlm-forecast-{horizon}-") as temp_dir:
                temp_path = Path(temp_dir)
                comp_path = temp_path / f"comparison_{horizon}.csv"
                result["comparison"].to_csv(comp_path)
                mlflow.log_artifact(str(comp_path))

                feat_path = temp_path / f"feature_list_{horizon}.json"
                feat_path.write_text(json.dumps(feature_cols), encoding="utf-8")
                mlflow.log_artifact(str(feat_path))

                if result["feature_importance"]:
                    fi_path = temp_path / f"feature_importance_{horizon}.json"
                    fi_path.write_text(
                        json.dumps(result["feature_importance"], indent=2), encoding="utf-8"
                    )
                    mlflow.log_artifact(str(fi_path))

            logger.info("MLflow run logged: %s", run.info.run_id)
            return run.info.run_id

    except Exception as exc:
        logger.warning("MLflow logging failed (%s) — training results still valid.", exc)
        return None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Train WLM forecast models")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--data", default="data/raw/historical_90d.parquet", help="Path to Parquet dataset"
    )
    parser.add_argument(
        "--events", default="data/raw/events_90d.parquet", help="Path to event labels"
    )
    parser.add_argument("--horizon", default="both", choices=["6h", "24h", "both"])
    parser.add_argument(
        "--mlflow-uri", default=None, help="MLflow tracking URI (overrides env var)"
    )
    parser.add_argument("--trials", type=int, default=20, help="LightGBM random-search trials")
    parser.add_argument(
        "--register", action="store_true", help="Register best model as challenger in MLflow"
    )
    parser.add_argument(
        "--save-bundle", action="store_true", help="Save best model bundles under models/"
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking (for reproducible DVC runs)",
    )
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.register and args.no_mlflow:
        parser.error("--register cannot be used with --no-mlflow")

    params_path = Path(args.params)
    data_path = Path(args.data)
    ensure_not_sealed_training_data(data_path)

    tracking_uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow = None
    if not args.no_mlflow:
        try:
            import mlflow as mlflow_client

            mlflow_client.set_tracking_uri(tracking_uri)
            mlflow_client.set_experiment("wlm-forecast")
            mlflow = mlflow_client
        except Exception as exc:
            if args.register:
                parser.error(f"Cannot connect to MLflow for registration: {exc}")
            logger.warning("MLflow unavailable; continuing without run tracking: %s", exc)

    # Load dataset and build features
    logger.info("Loading dataset from %s …", data_path)
    raw = pd.read_parquet(data_path)
    events_path = Path(args.events)
    ensure_not_sealed_training_data(events_path)
    event_labels = pd.read_parquet(events_path) if events_path.is_file() else None
    if event_labels is None:
        logger.warning(
            "Event labels are unavailable; model selection will use pooled bias as the "
            "normal-regime proxy."
        )
    grid = resample_to_grid(raw)
    boundaries = load_split_boundaries(params_path)
    profile = fit_consumption_profile(
        grid,
        train_start=boundaries.train_start,
        train_end=boundaries.val_start - pd.Timedelta(minutes=15),
    )
    features = build_forecasting_features(grid, profile=profile)
    logger.info("Grid rows: %d, feature columns: %d", len(features), len(features.columns))

    horizons = ["6h", "24h"] if args.horizon == "both" else [args.horizon]

    for horizon in horizons:
        run_context = nullcontext(None)
        if mlflow is not None:
            try:
                run_context = mlflow.start_run(run_name=f"forecast-{horizon}-manual")
            except Exception as exc:
                if args.register:
                    raise RuntimeError(f"Cannot start MLflow run for registration: {exc}") from exc
                logger.warning("Could not start MLflow run; training without tracking: %s", exc)

        with run_context as active_run:
            result = train_one_horizon(
                features,
                horizon,
                params=yaml.safe_load(params_path.read_text(encoding="utf-8")),
                profile=profile,
                mlflow_run=active_run,
                n_lgbm_trials=args.trials,
                boundaries=boundaries,
                events=event_labels,
            )
            run_id = (
                log_to_mlflow(result, params_path=params_path, data_path=data_path)
                if active_run is not None
                else None
            )

        # Print comparison table
        print(f"\n{'=' * 60}")
        print(f"Horizon: {horizon}  |  Best ML model: {result['best_model_name']}")
        print(f"{'=' * 60}")
        print(
            result["comparison"][["val_mae", "val_rmse", "val_skill", "test_mae", "test_rmse"]]
            .round(3)
            .to_string()
        )

        # Log to MLflow
        if run_id:
            print(f"\nMLflow run ID: {run_id}")
        elif not args.no_mlflow:
            logger.warning("No MLflow run was created for the %s forecast.", horizon)

        # Persist comparison to reports/
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        result["comparison"].to_csv(reports_dir / f"forecast_comparison_{horizon}.csv")

        # Save model bundles independently from registry side effects.
        if args.save_bundle or args.register:
            from wlm.models.bundle import ForecastBundle

            models_dir = Path("models")
            bundle_dir = models_dir / f"wlm-forecast-{horizon}"
            bundle = ForecastBundle(
                model=result["best_model"],
                horizon=horizon,
                feature_cols=result["feature_cols"],
                profile=profile,
                model_name=f"wlm-forecast-{horizon}",
                version="1",
                metadata={
                    "training_window": result["training_window"],
                    "val_mae": result["val_metrics"]["mae"],
                    "test_mae": result["test_metrics"]["mae"],
                    "best_model_name": result["best_model_name"],
                    "feature_set_hash": _feature_set_hash(result["feature_cols"]),
                    "bias_blend_weight": result["bias_blend_weight"],
                    "bias_blend_feature": "level",
                    "validation_normal_bias": result["validation_normal_bias"],
                    "test_normal_bias": result["test_normal_bias"],
                    "normal_bias_labels_available": result["normal_bias_labels_available"],
                    "validation_low_level_mae": result["validation_low_level_mae"],
                },
                reference_features=result["reference_features"],
            )
            bundle.save(bundle_dir)
            logger.info("Saved forecast bundle to %s", bundle_dir)

            if args.register and run_id:
                try:
                    from mlflow import MlflowClient
                    from mlflow.exceptions import MlflowException

                    client = MlflowClient(tracking_uri=tracking_uri)
                    client.log_artifacts(run_id, str(bundle_dir), artifact_path="model_bundle")
                    model_name = f"wlm-forecast-{horizon}"
                    try:
                        client.create_registered_model(model_name)
                    except MlflowException:
                        client.get_registered_model(model_name)

                    model_source = f"runs:/{run_id}/model_bundle"
                    mv = client.create_model_version(
                        name=model_name,
                        source=model_source,
                        run_id=run_id,
                    )
                    client.set_registered_model_alias(model_name, "challenger", mv.version)
                    print(
                        f"Registered {model_name} v{mv.version} with alias 'challenger' in MLflow"
                    )
                except Exception as reg_err:
                    raise RuntimeError(
                        f"Could not register {model_name} in MLflow Model Registry: {reg_err}"
                    ) from reg_err
            elif args.register:
                raise RuntimeError(
                    f"Model {horizon} was not registered because no MLflow run was available."
                )

    print("\nDone.")


if __name__ == "__main__":
    main()
