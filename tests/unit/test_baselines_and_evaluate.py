"""Tests for src/wlm/training/evaluate.py

Covers:
  - compute_metrics: correct MAE/RMSE/bias/skill/MAE_low values
  - NaN handling: NaN rows are excluded, all-NaN returns safe sentinel
  - skill: correct formula, NaN when no naive_mae given
  - MAE_low: restricted to level < 40 %, NaN when no low-level rows
  - evaluate_split: wires compute_metrics through a DataFrame correctly
  - summarise_baselines: returns a table with one row per model
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wlm.training.evaluate import (
    L_PER_PP,
    compute_metrics,
    evaluate_split,
    summarise_baselines,
)

# ---------------------------------------------------------------------------
# compute_metrics — exact numeric checks
# ---------------------------------------------------------------------------


class TestComputeMetrics:
    def test_perfect_prediction_gives_zero_errors(self):
        y = np.array([50.0, 60.0, 70.0])
        m = compute_metrics(y, y.copy())
        assert m["mae"] == pytest.approx(0.0)
        assert m["rmse"] == pytest.approx(0.0)
        assert m["bias"] == pytest.approx(0.0)

    def test_mae_and_mae_litres_relationship(self):
        y_true = np.array([50.0, 50.0])
        y_pred = np.array([53.0, 47.0])  # MAE = 3.0 pp
        m = compute_metrics(y_true, y_pred)
        assert m["mae"] == pytest.approx(3.0)
        assert m["mae_litres"] == pytest.approx(3.0 * L_PER_PP)

    def test_rmse_penalises_large_errors_more_than_mae(self):
        y_true = np.array([50.0, 50.0])
        y_pred = np.array([50.0, 60.0])  # one error of 10
        m = compute_metrics(y_true, y_pred)
        # MAE = 5.0, RMSE = sqrt(50) ≈ 7.07
        assert m["rmse"] > m["mae"]

    def test_bias_sign_convention(self):
        """Positive bias = over-prediction (pred > true)."""
        y_true = np.array([50.0, 50.0])
        y_pred = np.array([55.0, 55.0])  # always over
        m = compute_metrics(y_true, y_pred)
        assert m["bias"] == pytest.approx(5.0)

    def test_skill_formula(self):
        y_true = np.array([50.0, 60.0, 70.0])
        y_pred = np.array([51.0, 61.0, 71.0])  # MAE = 1.0
        m = compute_metrics(y_true, y_pred, naive_mae=4.0)
        assert m["skill"] == pytest.approx(1.0 - 1.0 / 4.0)

    def test_skill_is_nan_without_naive_mae(self):
        y = np.array([50.0, 60.0])
        m = compute_metrics(y, y + 1.0)
        assert np.isnan(m["skill"])

    def test_mae_low_uses_threshold(self):
        y_true = np.array([35.0, 70.0])  # first row is low level
        y_pred = np.array([40.0, 75.0])  # errors: 5 and 5
        level_now = np.array([30.0, 80.0])  # 30 < 40 → low; 80 ≥ 40 → normal
        m = compute_metrics(y_true, y_pred, level_now)
        # MAE_low covers only the first row: |40 − 35| = 5
        assert m["mae_low"] == pytest.approx(5.0)
        assert m["n_low"] == 1

    def test_mae_low_is_nan_when_no_low_level_rows(self):
        y = np.array([50.0, 60.0])
        level_now = np.array([80.0, 90.0])  # all above threshold
        m = compute_metrics(y, y + 1.0, level_now)
        assert np.isnan(m["mae_low"])
        assert m["n_low"] == 0

    def test_mae_low_is_nan_when_level_now_not_provided(self):
        y = np.array([30.0, 40.0])
        m = compute_metrics(y, y + 2.0)
        assert np.isnan(m["mae_low"])

    def test_n_total_counts_non_nan_rows(self):
        y_true = np.array([50.0, np.nan, 70.0])
        y_pred = np.array([50.0, 60.0, np.nan])
        m = compute_metrics(y_true, y_pred)
        assert m["n_total"] == 1  # only row 0 has both values valid

    def test_all_nan_returns_safe_sentinels(self):
        y = np.array([np.nan, np.nan])
        m = compute_metrics(y, y.copy())
        assert np.isnan(m["mae"])
        assert np.isnan(m["rmse"])
        assert m["n_total"] == 0

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="length"):
            compute_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    def test_accepts_pandas_series(self):
        s = pd.Series([50.0, 60.0, 70.0])
        m = compute_metrics(s, s + 2.0)
        assert m["mae"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# evaluate_split — wires compute_metrics through a DataFrame
# ---------------------------------------------------------------------------


class TestEvaluateSplit:
    def _df(self) -> pd.DataFrame:
        n = 50
        return pd.DataFrame(
            {
                "level": np.linspace(80, 20, n),
                "target_level_6h": np.linspace(79, 19, n),
                "pred": np.linspace(78, 18, n),
                "regime": np.where(np.arange(n) < 25, "normal", "refill_window"),
            }
        )

    def test_overall_metrics_present(self):
        df = self._df()
        result = evaluate_split(df, "target_level_6h", pred_col="pred")
        for key in ("mae", "rmse", "bias", "skill", "mae_low", "n_total"):
            assert key in result

    def test_per_regime_breakdown(self):
        df = self._df()
        result = evaluate_split(df, "target_level_6h", pred_col="pred", regime_col="regime")
        assert "per_regime" in result
        assert "normal" in result["per_regime"]
        assert "refill_window" in result["per_regime"]


# ---------------------------------------------------------------------------
# summarise_baselines — comparison table
# ---------------------------------------------------------------------------


class TestSummariseBaselines:
    def _df(self) -> pd.DataFrame:
        n = 100
        return pd.DataFrame(
            {
                "level": np.linspace(80, 20, n),
                "target_level_6h": np.linspace(79, 19, n),
            }
        )

    def test_returns_dataframe_with_model_index(self):
        df = self._df()
        preds = {
            "persistence": df["level"].to_numpy(),
            "seasonal_naive": df["level"].to_numpy() - 0.5,
        }
        table = summarise_baselines(df, "target_level_6h", preds)
        assert isinstance(table, pd.DataFrame)
        assert "persistence" in table.index
        assert "seasonal_naive" in table.index

    def test_model_with_lower_mae_has_positive_skill_vs_other(self):
        df = self._df()
        # 'good' is closer to target than 'bad'
        preds = {
            "bad": df["level"].to_numpy(),
            "good": df["target_level_6h"].to_numpy() + 0.1,
        }
        table = summarise_baselines(df, "target_level_6h", preds)
        # 'good' should have higher skill (closer to 1) than 'bad'
        assert table.loc["good", "skill"] > table.loc["bad", "skill"]

    def test_all_metrics_columns_present(self):
        df = self._df()
        preds = {"b1": df["level"].to_numpy()}
        table = summarise_baselines(df, "target_level_6h", preds)
        for col in ("mae", "mae_litres", "rmse", "bias", "skill", "n_total"):
            assert col in table.columns
