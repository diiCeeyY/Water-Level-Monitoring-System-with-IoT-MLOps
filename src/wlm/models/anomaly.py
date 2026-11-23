"""Statistical anomaly detector based on IsolationForest (PROJECT_GUIDE.md §14.3).

Features:
  - IsolationForest model fitting with reproducible defaults
  - Anomaly scoring: -score_samples(X) (higher score = more anomalous)
  - Threshold calibration on validation split: targeting <= 1 false alarm / week
  - Persistence filter: requires >= 2 detections within the last 3 steps
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DEFAULT_N_ESTIMATORS: Final[int] = 200
DEFAULT_MAX_SAMPLES: Final[int] = 256
DEFAULT_RANDOM_STATE: Final[int] = 42

# 15-minute steps per standard 7-day week
STEPS_PER_WEEK: Final[int] = 4 * 24 * 7  # 672


@dataclass
class AnomalyDetector:
    """Wrapper for Isolation Forest with thresholding and persistence."""

    model: IsolationForest
    feature_cols: list[str]
    threshold: float = 0.5

    @classmethod
    def create(
        cls,
        feature_cols: list[str],
        *,
        n_estimators: int = DEFAULT_N_ESTIMATORS,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> AnomalyDetector:
        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=random_state,
            n_jobs=1,
        )
        return cls(model=model, feature_cols=feature_cols)

    def fit(self, features: pd.DataFrame) -> AnomalyDetector:
        """Fit IsolationForest on the training feature DataFrame (unlabeled)."""
        X = features[self.feature_cols].to_numpy(dtype=float, copy=True)
        # Impute any NaNs with column median before training
        col_medians = np.nanmedian(X, axis=0)
        col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_medians, inds[1])

        self.model.fit(X)
        self._col_medians = col_medians
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Compute anomaly score. Higher values indicate higher anomaly likelihood."""
        X = features[self.feature_cols].to_numpy(dtype=float, copy=True)
        if hasattr(self, "_col_medians"):
            inds = np.where(np.isnan(X))
            X[inds] = np.take(self._col_medians, inds[1])

        # Sklearn's score_samples returns negative anomaly score (lower = anomalous).
        # We negate it so higher score = more anomalous.
        raw_scores = -self.model.score_samples(X)
        return raw_scores

    def predict(
        self,
        features: pd.DataFrame,
        *,
        threshold: float | None = None,
        apply_persistence: bool = True,
    ) -> np.ndarray:
        """Return boolean anomaly predictions.

        Parameters
        ----------
        features:          DataFrame containing feature_cols.
        threshold:         Threshold to apply (defaults to self.threshold).
        apply_persistence: If True, requires >= 2 detections in a 3-step window.
        """
        thr = threshold if threshold is not None else self.threshold
        scores = self.score(features)
        raw_flags = scores >= thr

        if apply_persistence:
            return apply_persistence_filter(raw_flags, window=3, min_hits=2)
        return raw_flags

    def calibrate_threshold(
        self,
        val_features: pd.DataFrame,
        normal_mask: np.ndarray | pd.Series | None = None,
        *,
        max_fp_per_week: float = 1.0,
    ) -> float:
        """Calibrate decision threshold on validation set to limit false alarms.

        Parameters
        ----------
        val_features:    Feature DataFrame for validation period.
        normal_mask:     Boolean array where True indicates periods known to be normal.
                         If None, treats all validation rows as normal reference.
        max_fp_per_week: Target false alarm budget per 7-day period.

        Returns
        -------
        Calibrated threshold float.
        """
        scores = self.score(val_features)
        if normal_mask is not None:
            norm_scores = scores[np.asarray(normal_mask, dtype=bool)]
        else:
            norm_scores = scores

        if len(norm_scores) == 0:
            self.threshold = 0.5
            return self.threshold

        # Compute allowable false positive quantile
        # e.g. 1 FP per 672 steps => quantile ~ 1.0 - (1 / 672) ≈ 0.9985
        total_steps = len(norm_scores)
        allowed_fps = (total_steps / STEPS_PER_WEEK) * max_fp_per_week
        quantile = max(0.90, min(0.999, 1.0 - (allowed_fps / total_steps)))

        calibrated_thr = float(np.quantile(norm_scores, quantile))
        self.threshold = calibrated_thr
        return calibrated_thr


def apply_persistence_filter(
    flags: np.ndarray,
    window: int = 3,
    min_hits: int = 2,
) -> np.ndarray:
    """Filter transient single-step noise (requires >= min_hits in last window steps)."""
    flags_arr = np.asarray(flags, dtype=int)
    n = len(flags_arr)
    if n == 0:
        return np.array([], dtype=bool)

    s = pd.Series(flags_arr)
    rolling_hits = s.rolling(window=window, min_periods=1).sum().to_numpy()
    return rolling_hits >= min_hits
