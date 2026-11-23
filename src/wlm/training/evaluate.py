"""Forecast evaluation harness.

Computes all metrics required by PROJECT_GUIDE.md § 13.5 for a single
(predictions, actuals) pair and returns a typed dict.

Metrics
-------
mae          Mean Absolute Error (percentage points)
mae_litres   MAE × 11.78  (litres, using tank capacity constant)
rmse         Root Mean Squared Error (pp)
bias         Mean signed error — positive = over-prediction (pp)
skill        1 − MAE_model / MAE_best_naive  (requires naive_mae kwarg)
mae_low      MAE restricted to rows where current level < 40 %
n_total      Number of rows evaluated (NaN rows excluded)
n_low        Number of low-level rows

Usage
-----
>>> from wlm.training.evaluate import compute_metrics, evaluate_split
>>> metrics = compute_metrics(y_true, y_pred, level_now, naive_mae=naive_mae)
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
import pandas as pd

# Tank capacity constant (PROJECT_GUIDE §1.5): 1 pp = 11.78 L
L_PER_PP: float = 11.78

# "Low level" threshold below which errors matter more
LOW_LEVEL_THRESHOLD: float = 40.0

# Regime labels (for per-regime breakdown)
REGIME_NORMAL = "normal"
REGIME_REFILL = "refill_window"
REGIME_OUTAGE = "supply_outage"


class ForecastMetrics(TypedDict):
    mae: float
    mae_litres: float
    rmse: float
    bias: float
    skill: float  # NaN if no naive_mae provided
    mae_low: float  # NaN if no low-level rows
    n_total: int
    n_low: int


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    level_now: np.ndarray | pd.Series | None = None,
    *,
    naive_mae: float | None = None,
) -> ForecastMetrics:
    """Compute all forecast metrics for one split/horizon.

    Parameters
    ----------
    y_true:    Realised level values (pp).
    y_pred:    Predicted level values (pp).
    level_now: Current level at prediction time — used for MAE_low mask.
               If None, MAE_low is not computed (returns NaN).
    naive_mae: MAE of the best naive baseline — used to compute skill.
               If None, skill is returned as NaN.

    Returns
    -------
    ForecastMetrics dict with all computed values.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Align lengths
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true length {len(y_true)} != y_pred length {len(y_pred)}")

    # Drop rows where either value is NaN
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt = y_true[valid]
    yp = y_pred[valid]
    n_total = int(valid.sum())

    if n_total == 0:
        return ForecastMetrics(
            mae=float("nan"),
            mae_litres=float("nan"),
            rmse=float("nan"),
            bias=float("nan"),
            skill=float("nan"),
            mae_low=float("nan"),
            n_total=0,
            n_low=0,
        )

    errors = yp - yt
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors**2)))
    bias = float(np.mean(errors))
    mae_litres = mae * L_PER_PP

    # Skill vs best naive baseline
    skill = float("nan")
    if naive_mae is not None and naive_mae > 0:
        skill = float(1.0 - mae / naive_mae)

    # MAE in the low-level zone (level < 40 %)
    mae_low = float("nan")
    n_low = 0
    if level_now is not None:
        level_arr = np.asarray(level_now, dtype=float)[valid]
        low_mask = level_arr < LOW_LEVEL_THRESHOLD
        n_low = int(low_mask.sum())
        if n_low > 0:
            mae_low = float(np.mean(abs_errors[low_mask]))

    return ForecastMetrics(
        mae=mae,
        mae_litres=mae_litres,
        rmse=rmse,
        bias=bias,
        skill=skill,
        mae_low=mae_low,
        n_total=n_total,
        n_low=n_low,
    )


def evaluate_split(
    features: pd.DataFrame,
    horizon_col: str,
    *,
    pred_col: str,
    naive_mae: float | None = None,
    regime_col: str | None = None,
) -> dict[str, Any]:
    """Evaluate one (split, horizon, model) triple.

    Parameters
    ----------
    features:    Feature DataFrame with ``level`` (current), target column, and
                 optional regime column.
    horizon_col: Name of the target column (e.g. ``target_level_6h``).
    pred_col:    Name of the prediction column already attached to ``features``.
    naive_mae:   MAE of best naive for this split + horizon (for skill).
    regime_col:  Optional column with regime labels for per-regime breakdown.

    Returns
    -------
    Dict with overall metrics and optional per-regime sub-dicts.
    """
    y_true = features[horizon_col].to_numpy(dtype=float)
    y_pred = features[pred_col].to_numpy(dtype=float)
    level_now = features["level"].to_numpy(dtype=float) if "level" in features.columns else None

    overall = compute_metrics(y_true, y_pred, level_now, naive_mae=naive_mae)
    result: dict[str, Any] = dict(overall)

    # Per-regime breakdown
    if regime_col is not None and regime_col in features.columns:
        result["per_regime"] = {}
        for regime in features[regime_col].dropna().unique():
            mask = features[regime_col].eq(regime)
            regime_metrics = compute_metrics(
                y_true[mask.to_numpy()],
                y_pred[mask.to_numpy()],
                level_now[mask.to_numpy()] if level_now is not None else None,
                naive_mae=naive_mae,
            )
            result["per_regime"][str(regime)] = regime_metrics

    return result


def summarise_baselines(
    features: pd.DataFrame,
    horizon_col: str,
    baseline_preds: dict[str, np.ndarray],
    level_now: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return a comparison table of all baseline models for one split + horizon.

    Parameters
    ----------
    features:       Feature DataFrame.
    horizon_col:    Target column name (e.g. ``target_level_6h``).
    baseline_preds: Mapping from model name → predictions array.
    level_now:      Current level array for MAE_low; defaults to features["level"].

    Returns
    -------
    DataFrame with one row per model and columns matching ForecastMetrics.
    """
    y_true = features[horizon_col].to_numpy(dtype=float)
    if level_now is None and "level" in features.columns:
        level_now = features["level"].to_numpy(dtype=float)

    rows = []
    best_naive_mae: float | None = None

    # First pass: collect MAEs to compute skill in second pass
    maes: dict[str, float] = {}
    for name, preds in baseline_preds.items():
        m = compute_metrics(y_true, preds, level_now)
        maes[name] = m["mae"]

    if maes:
        finite = {k: v for k, v in maes.items() if not np.isnan(v)}
        if finite:
            best_naive_mae = min(finite.values())

    # Second pass: full metrics with skill
    for name, preds in baseline_preds.items():
        m = compute_metrics(y_true, preds, level_now, naive_mae=best_naive_mae)
        rows.append({"model": name, **m})

    return pd.DataFrame(rows).set_index("model")
