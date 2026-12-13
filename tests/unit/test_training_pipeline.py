"""Tests for the training pipeline (src/wlm/training/train_forecast.py).

LightGBM and scikit-learn tests are skipped when those packages are not
installed — this is expected in environments without ML dependencies.

Install them first:
  pip install lightgbm scikit-learn

Then re-run to get the full suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wlm.features.forecasting import build_forecasting_features
from wlm.models.baselines import PersistenceBaseline, SeasonalNaiveBaseline
from wlm.training.evaluate import compute_metrics
from wlm.training.split import apply_split, load_split_boundaries

# ---------------------------------------------------------------------------
# Shared tiny synthetic dataset fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_features():
    """98 days of 15-min grid data with features and both targets for fast testing."""
    n_days = 98
    periods = n_days * 96  # 96 steps per day
    time = pd.date_range("2026-07-01", periods=periods, freq="15min", tz="UTC")
    level = 80 - (np.arange(periods) % 400) * 0.1
    level = np.clip(level, 15, 95)
    grid = pd.DataFrame(
        {
            "device_id": "tank-01",
            "time": time,
            "level": level,
            "volume_l": level * 11.78,
            "pump_frac": np.where(np.arange(periods) % 96 < 4, 1.0, 0.0),
            "valid_frac": 1.0,
            "valid_count": 15,
            "message_count": 15,
        }
    )
    return build_forecasting_features(grid)


# ---------------------------------------------------------------------------
# Split tests (no ML libs needed)
# ---------------------------------------------------------------------------


class TestSplitOnRealParams:
    def test_all_splits_non_empty(self, tiny_features):
        b = load_split_boundaries("params.yaml")
        train, val, test = apply_split(tiny_features, b, horizon_col="target_level_6h")
        assert len(train) > 0, "Train split is empty"
        assert len(val) > 0, "Val split is empty"
        assert len(test) > 0, "Test split is empty"

    def test_no_target_nan_in_any_split(self, tiny_features):
        b = load_split_boundaries("params.yaml")
        for col in ("target_level_6h", "target_level_24h"):
            train, val, test = apply_split(tiny_features, b, horizon_col=col)
            for split_df, name in [(train, "train"), (val, "val"), (test, "test")]:
                assert not split_df[col].isna().any(), f"NaN target in {name}/{col}"

    def test_baselines_produce_predictions_for_each_split(self, tiny_features):
        b = load_split_boundaries("params.yaml")
        train, val, test = apply_split(tiny_features, b, horizon_col="target_level_6h")

        b1 = PersistenceBaseline()
        b2 = SeasonalNaiveBaseline(horizon_h=6)

        for split_df, name in [(train, "train"), (val, "val"), (test, "test")]:
            p1 = b1.predict(split_df)
            p2 = b2.predict(split_df)
            assert len(p1) == len(split_df), f"B1 length mismatch on {name}"
            assert len(p2) == len(split_df), f"B2 length mismatch on {name}"

    def test_baseline_mae_is_finite_on_val_set(self, tiny_features):
        b = load_split_boundaries("params.yaml")
        _, val, _ = apply_split(tiny_features, b, horizon_col="target_level_6h")

        b1 = PersistenceBaseline()
        m = compute_metrics(
            val["target_level_6h"].to_numpy(),
            b1.predict(val),
            val["level"].to_numpy(),
        )
        assert np.isfinite(m["mae"]), "Persistence MAE is not finite on val set"
        assert m["mae"] > 0, "Persistence MAE should be > 0 on a changing signal"


# ---------------------------------------------------------------------------
# Ridge tests (requires scikit-learn)
# ---------------------------------------------------------------------------

sklearn = pytest.importorskip("sklearn", reason="scikit-learn not installed — skipping Ridge tests")


class TestRidgeTraining:
    def test_ridge_pipeline_fits_and_predicts(self, tiny_features):
        from wlm.training.train_forecast import _get_feature_columns, train_ridge

        b = load_split_boundaries("params.yaml")
        train, val, _ = apply_split(tiny_features, b, horizon_col="target_level_6h")
        feature_cols = _get_feature_columns(tiny_features)

        X_tr = train[feature_cols].to_numpy(dtype=float)
        y_tr = train["target_level_6h"].to_numpy(dtype=float)
        X_va = val[feature_cols].to_numpy(dtype=float)
        y_va = val["target_level_6h"].to_numpy(dtype=float)

        pipe = train_ridge(X_tr, y_tr, X_va, y_va)
        preds = pipe.validation_predictions_
        final_preds = pipe.predict(X_va)

        assert len(preds) == len(y_va)
        assert np.isfinite(preds).all(), "Ridge produced non-finite predictions"
        assert len(final_preds) == len(y_va)
        assert np.isfinite(final_preds).all()

    def test_ridge_mae_beats_or_matches_persistence_on_val(self, tiny_features):
        """Ridge should not be dramatically worse than persistence."""
        from wlm.training.train_forecast import _get_feature_columns, train_ridge

        b = load_split_boundaries("params.yaml")
        train, val, _ = apply_split(tiny_features, b, horizon_col="target_level_6h")
        feature_cols = _get_feature_columns(tiny_features)

        X_tr = train[feature_cols].to_numpy(dtype=float)
        y_tr = train["target_level_6h"].to_numpy(dtype=float)
        X_va = val[feature_cols].to_numpy(dtype=float)
        y_va = val["target_level_6h"].to_numpy(dtype=float)

        pipe = train_ridge(X_tr, y_tr, X_va, y_va)
        ridge_mae = float(np.mean(np.abs(y_va - pipe.validation_predictions_)))

        # Persistence baseline
        persist_mae = float(np.mean(np.abs(y_va - val["level"].to_numpy())))

        # Ridge should be within 3× of persistence (a sanity check, not a quality gate)
        assert ridge_mae < persist_mae * 3, (
            f"Ridge MAE ({ridge_mae:.2f}) is suspiciously high vs persistence ({persist_mae:.2f})"
        )

    def test_ridge_has_best_alpha_attribute(self, tiny_features):
        from wlm.training.train_forecast import _get_feature_columns, train_ridge

        b = load_split_boundaries("params.yaml")
        train, val, _ = apply_split(tiny_features, b, horizon_col="target_level_6h")
        feature_cols = _get_feature_columns(tiny_features)

        X_tr = train[feature_cols].to_numpy(dtype=float)
        y_tr = train["target_level_6h"].to_numpy(dtype=float)
        X_va = val[feature_cols].to_numpy(dtype=float)
        y_va = val["target_level_6h"].to_numpy(dtype=float)

        pipe = train_ridge(X_tr, y_tr, X_va, y_va)
        assert hasattr(pipe, "_best_alpha"), "Ridge pipeline missing _best_alpha attribute"
        assert pipe._best_alpha > 0


# ---------------------------------------------------------------------------
# LightGBM tests (requires lightgbm + scikit-learn)
# ---------------------------------------------------------------------------

lgb = pytest.importorskip("lightgbm", reason="lightgbm not installed — skipping LightGBM tests")


class TestLGBMTraining:
    def test_lgbm_l2_fits_and_predicts(self, tiny_features):
        from wlm.training.train_forecast import _get_feature_columns, train_lgbm

        b = load_split_boundaries("params.yaml")
        train, val, _ = apply_split(tiny_features, b, horizon_col="target_level_6h")
        feature_cols = _get_feature_columns(tiny_features)

        X_tr = train[feature_cols].to_numpy(dtype=float)
        y_tr = train["target_level_6h"].to_numpy(dtype=float)
        X_va = val[feature_cols].to_numpy(dtype=float)
        y_va = val["target_level_6h"].to_numpy(dtype=float)

        model = train_lgbm(X_tr, y_tr, X_va, y_va, objective="regression", n_trials=3)
        assert model is not None
        preds = model.validation_predictions_
        final_preds = model.predict(X_va)
        assert len(preds) == len(y_va)
        assert np.isfinite(preds).all()
        assert len(final_preds) == len(y_va)
        assert np.isfinite(final_preds).all()

    def test_lgbm_beats_persistence_on_val(self, tiny_features):
        """LightGBM MAE must be < persistence MAE on val (the mandatory criterion)."""
        from wlm.training.train_forecast import _get_feature_columns, train_lgbm

        b = load_split_boundaries("params.yaml")
        train, val, _ = apply_split(tiny_features, b, horizon_col="target_level_6h")
        feature_cols = _get_feature_columns(tiny_features)

        X_tr = train[feature_cols].to_numpy(dtype=float)
        y_tr = train["target_level_6h"].to_numpy(dtype=float)
        X_va = val[feature_cols].to_numpy(dtype=float)
        y_va = val["target_level_6h"].to_numpy(dtype=float)

        model = train_lgbm(X_tr, y_tr, X_va, y_va, objective="regression", n_trials=5)
        lgbm_mae = float(np.mean(np.abs(y_va - model.validation_predictions_)))
        persist_mae = float(np.mean(np.abs(y_va - val["level"].to_numpy())))

        assert lgbm_mae < persist_mae, (
            f"LightGBM MAE ({lgbm_mae:.3f}) did not beat persistence ({persist_mae:.3f})"
        )

    def test_train_one_horizon_returns_expected_keys(self, tiny_features):
        """Full train_one_horizon() pipeline contract."""
        import yaml

        from wlm.training.train_forecast import train_one_horizon

        params = yaml.safe_load(open("params.yaml"))
        result = train_one_horizon(tiny_features, "6h", params=params, n_lgbm_trials=3)

        required_keys = {
            "horizon",
            "feature_cols",
            "profile",
            "best_model",
            "best_model_name",
            "comparison",
            "val_metrics",
            "test_metrics",
        }
        assert required_keys.issubset(result.keys())
        assert result["horizon"] == "6h"
        assert result["best_model"] is not None
        assert isinstance(result["comparison"], pd.DataFrame)
        assert "persistence" in result["comparison"].index
        assert "lgbm_l2" in result["comparison"].index

    def test_comparison_table_has_all_metric_columns(self, tiny_features):
        import yaml

        from wlm.training.train_forecast import train_one_horizon

        params = yaml.safe_load(open("params.yaml"))
        result = train_one_horizon(tiny_features, "6h", params=params, n_lgbm_trials=2)

        for col in ("val_mae", "val_rmse", "val_skill", "test_mae", "test_rmse"):
            assert col in result["comparison"].columns, f"Missing column: {col}"


def test_forecast_selection_calibrates_normal_bias_without_harming_low_levels():
    from wlm.training.train_forecast import select_forecast

    actual = np.r_[np.full(80, 50.0), 20.0]
    level = np.r_[np.full(80, 50.0), 12.0]
    predictions = {"candidate": np.r_[np.full(80, 40.0), 60.0]}

    name, weight = select_forecast(
        predictions,
        actual,
        level,
        baseline_mae=15.0,
        normal_mask=np.r_[np.ones(80, dtype=bool), False],
        low_level_baseline_mae=1.0,
    )

    assert name == "candidate"
    assert weight == 0.85


def test_forecast_selection_rejects_candidates_that_miss_validation_constraints():
    from wlm.training.train_forecast import select_forecast

    with pytest.raises(ValueError, match="No forecast candidate satisfies"):
        select_forecast(
            {"candidate": np.full(20, 40.0)},
            np.full(20, 50.0),
            np.full(20, 50.0),
            baseline_mae=15.0,
            normal_mask=np.ones(20, dtype=bool),
            max_bias=0.1,
            max_abs_pooled_bias=0.1,
        )
