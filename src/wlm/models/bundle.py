"""Model packaging bundle format (PROJECT_GUIDE.md §15.5).

Packages a trained model together with its feature list, consumption profile,
calibrated thresholds, and metadata into a self-contained directory or tarball
for deployment to MLflow and FastAPI serving.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_feature_set_hash(feature_cols: list[str]) -> str:
    """Deterministic hash of the ordered feature list for compatibility checks."""
    content = json.dumps(feature_cols, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


@dataclass
class ForecastBundle:
    """Self-contained bundle for a forecasting model (6h or 24h)."""

    model: Any
    horizon: str
    feature_cols: list[str]
    profile: pd.DataFrame
    model_name: str
    version: str = "1"
    metadata: dict[str, Any] | None = None
    reference_features: pd.DataFrame | None = None

    @property
    def feature_set_hash(self) -> str:
        return compute_feature_set_hash(self.feature_cols)

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """Generate level forecasts given a features DataFrame."""
        missing = [col for col in self.feature_cols if col not in features_df.columns]
        if missing:
            raise ValueError(f"Features missing required columns for {self.horizon}: {missing}")

        X = features_df[self.feature_cols].to_numpy(dtype=float, copy=True)
        preds = self.model.predict(X)
        extra = self.metadata or {}
        blend_weight = float(extra.get("bias_blend_weight", 0.0))
        if blend_weight:
            blend_feature = str(extra.get("bias_blend_feature", "level"))
            if blend_feature not in features_df.columns:
                raise ValueError(
                    f"Bias calibration requires missing column '{blend_feature}' "
                    f"for the {self.horizon} forecast"
                )
            persistence = features_df[blend_feature].to_numpy(dtype=float)
            preds = (1.0 - blend_weight) * preds + blend_weight * persistence
        return np.clip(preds, 0.0, 100.0)

    def save(self, bundle_dir: str | Path) -> Path:
        """Save bundle to disk."""
        path = Path(bundle_dir)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, path / "model.joblib")

        (path / "feature_list.json").write_text(
            json.dumps(self.feature_cols, indent=2), encoding="utf-8"
        )

        self.profile.to_json(path / "profile.json", orient="records", indent=2)
        if self.reference_features is not None:
            if self.reference_features.empty or self.reference_features.columns.has_duplicates:
                raise ValueError("reference_features must be non-empty with unique columns.")
            self.reference_features.to_parquet(path / "reference_features.parquet", index=False)

        meta = {
            "model_name": self.model_name,
            "horizon": self.horizon,
            "version": self.version,
            "feature_set_hash": self.feature_set_hash,
            "extra": self.metadata or {},
        }
        (path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Saved forecast bundle to %s", path)
        return path

    @classmethod
    def load(cls, bundle_dir: str | Path) -> ForecastBundle:
        """Load bundle from disk."""
        path = Path(bundle_dir)
        if not path.exists():
            raise FileNotFoundError(f"Bundle directory {path} does not exist")

        model = joblib.load(path / "model.joblib")
        feature_cols = json.loads((path / "feature_list.json").read_text(encoding="utf-8"))
        profile_data = json.loads((path / "profile.json").read_text(encoding="utf-8"))
        profile = pd.DataFrame(profile_data)
        reference_features_path = path / "reference_features.parquet"
        reference_features = (
            pd.read_parquet(reference_features_path) if reference_features_path.exists() else None
        )

        meta_path = path / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {}

        return cls(
            model=model,
            horizon=meta.get("horizon", "6h"),
            feature_cols=feature_cols,
            profile=profile,
            model_name=meta.get("model_name", "unknown"),
            version=meta.get("version", "1"),
            metadata=meta.get("extra", {}),
            reference_features=reference_features,
        )


@dataclass
class AnomalyBundle:
    """Self-contained bundle for the anomaly detection model (IsolationForest + thresholds)."""

    detector: Any
    model_name: str = "wlm-anomaly-iforest"
    version: str = "1"
    metadata: dict[str, Any] | None = None
    profile: pd.DataFrame | None = None

    def score_step(self, anomaly_features_df: pd.DataFrame) -> dict[str, Any]:
        """Compute anomaly score and is_anomaly flag for input features."""
        scores = self.detector.score(anomaly_features_df)
        preds = self.detector.predict(anomaly_features_df, apply_persistence=False)
        score = float(scores[0]) if len(scores) > 0 else 0.0
        is_anom = bool(preds[0]) if len(preds) > 0 else False

        threshold = getattr(self.detector, "threshold", 0.5)
        return {
            "anomaly_score": round(score, 4),
            "threshold": round(float(threshold), 4),
            "is_anomaly": is_anom,
        }

    def save(self, bundle_dir: str | Path) -> Path:
        """Save bundle to disk."""
        path = Path(bundle_dir)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.detector, path / "detector.joblib")

        threshold = getattr(self.detector, "threshold", 0.5)
        feature_cols = getattr(self.detector, "feature_cols", [])
        thresholds = {
            "threshold": float(threshold),
            "feature_names": feature_cols,
        }
        (path / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
        if self.profile is not None:
            self.profile.to_json(path / "profile.json", orient="records", indent=2)

        meta = {
            "model_name": self.model_name,
            "version": self.version,
            "extra": self.metadata or {},
        }
        (path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Saved anomaly bundle to %s", path)
        return path

    @classmethod
    def load(cls, bundle_dir: str | Path) -> AnomalyBundle:
        """Load bundle from disk."""
        path = Path(bundle_dir)
        if not path.exists():
            raise FileNotFoundError(f"Bundle directory {path} does not exist")

        detector = joblib.load(path / "detector.joblib")
        meta_path = path / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        profile_path = path / "profile.json"
        profile = (
            pd.DataFrame(json.loads(profile_path.read_text(encoding="utf-8")))
            if profile_path.exists()
            else None
        )

        return cls(
            detector=detector,
            model_name=meta.get("model_name", "wlm-anomaly-iforest"),
            version=meta.get("version", "1"),
            metadata=meta.get("extra", {}),
            profile=profile,
        )
