"""Tests for src/wlm/models/baselines.py

Covers:
  - B1 Persistence: output equals current level, handles NaNs
  - B2 Seasonal-naive: correct lag selection for 6 h and 24 h horizons
  - B3 Rate extrapolation: fit + predict contract, clipping at [0, 100]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wlm.features.forecasting import build_forecasting_features
from wlm.models.baselines import (
    PersistenceBaseline,
    RateExtrapolationBaseline,
    SeasonalNaiveBaseline,
)

# ---------------------------------------------------------------------------
# Shared fixture: a small synthetic feature DataFrame
# ---------------------------------------------------------------------------


def _make_features(n: int = 400) -> pd.DataFrame:
    """Return a small but complete feature frame built through the real pipeline."""
    time = pd.date_range("2026-07-01", periods=n, freq="15min", tz="UTC")
    level = 80 - np.arange(n) * 0.05
    grid = pd.DataFrame(
        {
            "device_id": "tank-01",
            "time": time,
            "level": level.clip(0, 100),
            "volume_l": level.clip(0, 100) * 11.78,
            "pump_frac": np.where(np.arange(n) % 96 < 4, 1.0, 0.0),
            "valid_frac": 1.0,
            "valid_count": 15,
            "message_count": 15,
        }
    )
    return build_forecasting_features(grid)


# ---------------------------------------------------------------------------
# B1 — Persistence
# ---------------------------------------------------------------------------


class TestPersistenceBaseline:
    def test_prediction_equals_current_level(self):
        features = _make_features()
        b1 = PersistenceBaseline()
        preds = b1.predict(features)

        np.testing.assert_array_equal(preds, features["level"].to_numpy())

    def test_output_length_matches_input(self):
        features = _make_features(100)
        preds = PersistenceBaseline().predict(features)
        assert len(preds) == 100

    def test_name_attribute(self):
        assert PersistenceBaseline.name == "persistence"


# ---------------------------------------------------------------------------
# B2 — Seasonal-naive
# ---------------------------------------------------------------------------


class TestSeasonalNaiveBaseline:
    def test_6h_horizon_uses_18h_ago_lag(self):
        """6 h horizon → offset = 6 − 24 = −18 h = 72 steps (lag_72)."""
        b2 = SeasonalNaiveBaseline(horizon_h=6)
        assert b2._lag_steps == 72  # 18 h / 0.25 h per step

    def test_24h_horizon_equals_persistence(self):
        """24 h horizon → offset = 24 − 24 = 0 → lag_0 → current level."""
        features = _make_features()
        b1_preds = PersistenceBaseline().predict(features)
        b2_preds = SeasonalNaiveBaseline(horizon_h=24).predict(features)
        # Both should produce current level (B2 24h reduces to B1)
        np.testing.assert_array_equal(b2_preds, b1_preds)

    def test_6h_predictions_match_lag72_column(self):
        features = _make_features()
        b2 = SeasonalNaiveBaseline(horizon_h=6)
        preds = b2.predict(features)

        assert "lag_72" in features.columns
        expected = features["lag_72"].to_numpy(dtype=float)
        np.testing.assert_array_equal(preds, expected)
        assert np.isfinite(preds[72:]).all()

    def test_missing_lag_column_returns_nan_array(self):
        """If the required lag is not in the DataFrame, return NaNs gracefully."""
        features = _make_features(10)
        b2 = SeasonalNaiveBaseline(horizon_h=6)
        b2._lag_steps = 9999  # Force a lag that cannot exist
        preds = b2.predict(features)
        assert np.all(np.isnan(preds))

    def test_name_attribute(self):
        assert SeasonalNaiveBaseline(horizon_h=6).name == "seasonal_naive"


# ---------------------------------------------------------------------------
# B3 — Rate extrapolation
# ---------------------------------------------------------------------------


class TestRateExtrapolationBaseline:
    def test_fit_requires_no_error(self):
        features = _make_features()
        b3 = RateExtrapolationBaseline(horizon_h=6)
        b3.fit(features)  # should not raise

    def test_predict_raises_before_fit(self):
        features = _make_features(50)
        b3 = RateExtrapolationBaseline(horizon_h=6)
        with pytest.raises(RuntimeError, match="fit\\(\\)"):
            b3.predict(features)

    def test_predictions_clipped_to_0_100(self):
        """Extrapolated values must stay in [0, 100]."""
        features = _make_features()
        b3 = RateExtrapolationBaseline(horizon_h=24)
        b3.fit(features)
        preds = b3.predict(features)
        valid = preds[~np.isnan(preds)]
        assert valid.min() >= 0.0
        assert valid.max() <= 100.0

    def test_output_length_matches_input(self):
        features = _make_features(80)
        b3 = RateExtrapolationBaseline(horizon_h=6)
        b3.fit(features)
        preds = b3.predict(features)
        assert len(preds) == 80

    def test_zero_rate_returns_current_level(self):
        """If the fitted rate is 0, predictions equal the current level."""
        features = _make_features(100)
        b3 = RateExtrapolationBaseline(horizon_h=6)
        b3._rate_pp_per_h = 0.0  # Manually set rate to 0
        preds = b3.predict(features)
        np.testing.assert_array_almost_equal(preds, features["level"].to_numpy())

    def test_name_attribute(self):
        assert RateExtrapolationBaseline(horizon_h=6).name == "rate_extrapolation"
