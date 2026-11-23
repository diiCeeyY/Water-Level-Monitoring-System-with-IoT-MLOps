"""Naive forecast baselines: Persistence (B1), Seasonal-Naive (B2), Rate-Extrapolation (B3).

These are the bar that every trained model must beat.

Formulae from PROJECT_GUIDE.md § 13.3:
  B1 Persistence           ŷ(t+h) = level(t)
  B2 Seasonal-naive (24 h) ŷ(t+h) = level(t + h − 24h·⌈h/24h⌉)
                             6 h horizon  → level 18 h ago  (6 − 24 = −18 h offset)
                             24 h horizon → level 24 h ago  (same as B1 for 24 h)
  B3 Rate extrapolation    ŷ = clip(level(t) − h·r, 0, 100)
                             r = recent mean net outflow rate on pump-off steps (pp/h)
                             Fitted on the training window; not part of pass/fail.

All three accept a feature DataFrame produced by
``wlm.features.forecasting.build_forecasting_features`` and return a 1-D
NumPy array of predictions in percentage points (pp), aligned row-for-row.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd

# Grid step in hours — 15 min = 0.25 h
GRID_STEP_H: Final[float] = 0.25

# How many grid steps = 1 hour
STEPS_PER_HOUR: Final[int] = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lag_col(steps: int) -> str:
    """Column name for a lag of `steps` grid steps (produced by forecasting.py)."""
    return f"lag_{steps}"


def _recent_rate_col() -> str:
    """Column name for the pump-off outflow rate feature."""
    return "outflow_lph_recent"


# ---------------------------------------------------------------------------
# B1 — Persistence
# ---------------------------------------------------------------------------


class PersistenceBaseline:
    """B1: predict the current level unchanged at any horizon.

    ``ŷ(t+h) = level(t)``
    """

    name: str = "persistence"

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return current level repeated for every row."""
        return features["level"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# B2 — Seasonal-naive (24 h seasonality)
# ---------------------------------------------------------------------------


class SeasonalNaiveBaseline:
    """B2: use the level from the same time-of-day, one day earlier.

    For horizon h:
        offset = h − 24·⌈h/24⌉   (always negative or zero)
        ŷ(t+h) = level(t + offset)

    In grid-step terms:
        6 h  → offset = 6 − 24 = −18 h = −72 steps  → lag_72
        24 h → offset = 24 − 24 =   0 h =   0 steps  → lag_0 == level(t)
    """

    name: str = "seasonal_naive"

    def __init__(self, horizon_h: float) -> None:
        self.horizon_h = horizon_h
        # Number of 24 h periods that fit in h (ceiling, min 1)
        periods = math.ceil(horizon_h / 24) if horizon_h > 0 else 1
        offset_h = horizon_h - 24 * periods  # negative or zero
        self._lag_steps = round(-offset_h / GRID_STEP_H)  # positive lag

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._lag_steps == 0:
            # offset is exactly 0 → same as persistence
            return features["level"].to_numpy(dtype=float)
        col = _lag_col(self._lag_steps)
        if col not in features.columns:
            # Fall back gracefully if the lag is not pre-computed
            return np.full(len(features), np.nan)
        return features[col].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# B3 — Rate extrapolation (informational only)
# ---------------------------------------------------------------------------


class RateExtrapolationBaseline:
    """B3: extrapolate at the fitted pump-off outflow rate.

    ``ŷ = clip(level(t) − h·r, 0, 100)``

    ``r`` is the mean net outflow rate (pp/h) during pump-off intervals, fitted
    on the training rows.  At inference it uses the ``outflow_lph_recent``
    feature (converted from L/h to pp/h using tank capacity from params).

    B3 is *reported* but NOT part of the mandatory pass/fail criterion.
    """

    name: str = "rate_extrapolation"

    def __init__(
        self,
        horizon_h: float,
        capacity_l: float = 1178.0,
        level_range_pct: float = 100.0,
    ) -> None:
        self.horizon_h = horizon_h
        # Conversion: 1 pp = capacity_l / level_range_pct litres
        self._l_per_pp = capacity_l / level_range_pct
        self._rate_pp_per_h: float | None = None

    def fit(self, train_features: pd.DataFrame) -> "RateExtrapolationBaseline":
        """Fit r on training rows where the pump is mostly off."""
        pump_off = (
            train_features["pump_frac"].lt(0.1)
            if "pump_frac" in train_features.columns
            else pd.Series(True, index=train_features.index)
        )
        col = _recent_rate_col()
        if col in train_features.columns:
            rates = train_features.loc[pump_off, col] / self._l_per_pp  # L/h → pp/h
            self._rate_pp_per_h = float(rates.clip(lower=0).median()) if not rates.empty else 0.0
        else:
            # Derive from level differences if the feature is missing
            if "level" in train_features.columns:
                diff = -train_features.loc[pump_off, "level"].diff()
                rate_per_step = diff.clip(lower=0).median()
                self._rate_pp_per_h = float(rate_per_step / GRID_STEP_H)
            else:
                self._rate_pp_per_h = 0.0
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._rate_pp_per_h is None:
            raise RuntimeError("Call fit() before predict()")
        level = features["level"].to_numpy(dtype=float)
        predicted = level - self.horizon_h * self._rate_pp_per_h
        return np.clip(predicted, 0.0, 100.0)
