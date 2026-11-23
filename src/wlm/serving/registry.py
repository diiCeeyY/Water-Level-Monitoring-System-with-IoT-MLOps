"""Model registry resolver and in-memory container for served models (PROJECT_GUIDE.md §17.3)."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.serving.deps import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class LoadedModelContainer:
    """Thread-safe container holding champion models in memory."""

    forecast_6h: ForecastBundle
    forecast_24h: ForecastBundle
    anomaly: AnomalyBundle
    loaded_at: datetime
    source: str  # 'mlflow' or 'local_cache' or 'fallback'


class ModelRegistryService:
    """Manages loading, caching, and atomic swapping of champion models."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._container: LoadedModelContainer | None = None

    @property
    def is_loaded(self) -> bool:
        return self._container is not None

    def get_container(self) -> LoadedModelContainer:
        with self._lock:
            if self._container is None:
                raise RuntimeError("Models not loaded yet")
            return self._container

    def load_champion_models(self) -> LoadedModelContainer:
        """Resolve and load champion models from MLflow or local cache."""
        cache_dir = Path(self.settings.model_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        loaded_6h: ForecastBundle | None = None
        loaded_24h: ForecastBundle | None = None
        loaded_anom: AnomalyBundle | None = None
        source = "local_cache"

        # 1. Attempt loading from MLflow Model Registry if reachable
        mlflow_reachable = False
        try:
            import socket
            from urllib.parse import urlparse

            parsed = urlparse(self.settings.mlflow_tracking_uri)
            host = parsed.hostname or "localhost"
            port = parsed.port or 5000
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                mlflow_reachable = True
            sock.close()
        except Exception:
            mlflow_reachable = False

        if mlflow_reachable:
            try:
                import mlflow
                from mlflow import MlflowClient

                mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
                client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)

                def _load_mlflow_model(name: str):
                    mv = client.get_model_version_by_alias(name, "champion")
                    local_path = mlflow.artifacts.download_artifacts(
                        artifact_uri=f"models:/{name}@{mv.version}",
                        dst_path=str(cache_dir / name),
                    )
                    return mv.version, Path(local_path)

                try:
                    v6, p6 = _load_mlflow_model("wlm-forecast-6h")
                    loaded_6h = ForecastBundle.load(p6)
                    loaded_6h.version = str(v6)

                    v24, p24 = _load_mlflow_model("wlm-forecast-24h")
                    loaded_24h = ForecastBundle.load(p24)
                    loaded_24h.version = str(v24)

                    va, pa = _load_mlflow_model("wlm-anomaly-iforest")
                    loaded_anom = AnomalyBundle.load(pa)
                    loaded_anom.version = str(va)

                    source = "mlflow"
                    logger.info("Successfully loaded champion models from MLflow")
                except Exception as mlf_err:
                    logger.info(
                        "Could not resolve champion models in MLflow (%s); using local cache",
                        mlf_err,
                    )
            except Exception as exc:
                logger.info("MLflow client failure: %s", exc)
        else:
            logger.info("MLflow server not reachable; using local cache")

        # 2. If not loaded from MLflow, try local cache directory
        if loaded_6h is None:
            dir_6h = cache_dir / "wlm-forecast-6h"
            if dir_6h.exists() and (dir_6h / "model.joblib").exists():
                loaded_6h = ForecastBundle.load(dir_6h)

        if loaded_24h is None:
            dir_24h = cache_dir / "wlm-forecast-24h"
            if dir_24h.exists() and (dir_24h / "model.joblib").exists():
                loaded_24h = ForecastBundle.load(dir_24h)

        if loaded_anom is None:
            dir_anom = cache_dir / "wlm-anomaly-iforest"
            if dir_anom.exists() and (dir_anom / "detector.joblib").exists():
                loaded_anom = AnomalyBundle.load(dir_anom)

        # 3. If any model is still missing, synthesize a robust baseline bundle from historical data
        if loaded_6h is None or loaded_24h is None or loaded_anom is None:
            logger.info("Synthesizing missing model bundles from dataset...")
            loaded_6h, loaded_24h, loaded_anom = self._build_default_bundles(cache_dir)
            source = "synthesized_fallback"

        new_container = LoadedModelContainer(
            forecast_6h=loaded_6h,
            forecast_24h=loaded_24h,
            anomaly=loaded_anom,
            loaded_at=datetime.now(timezone.utc),
            source=source,
        )

        with self._lock:
            self._container = new_container

        logger.info("Models loaded successfully (source: %s)", source)
        return new_container

    def _build_default_bundles(
        self, cache_dir: Path
    ) -> tuple[ForecastBundle, ForecastBundle, AnomalyBundle]:
        """Build initial champion model bundles from historical data and save to cache."""
        from sklearn.linear_model import Ridge

        from wlm.features.anomaly import build_anomaly_features
        from wlm.features.forecasting import build_forecasting_features, fit_consumption_profile
        from wlm.features.grid import resample_to_grid
        from wlm.models.anomaly import AnomalyDetector

        raw_path = Path(self.settings.data_fallback_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Cannot initialize models: {raw_path} not found")

        raw = pd.read_parquet(raw_path)
        grid = resample_to_grid(raw)
        train_end = grid["time"].iloc[int(len(grid) * 0.7)]
        profile = fit_consumption_profile(grid, train_end=train_end)
        forecasting_features = build_forecasting_features(grid, profile=profile)

        # Build feature columns
        feat_cols = [
            col
            for col in forecasting_features.columns
            if col not in ("time", "device_id", "target_level_6h", "target_level_24h")
        ]

        # 6h model
        valid_6h = forecasting_features["target_level_6h"].notna()
        X_6h = forecasting_features.loc[valid_6h, feat_cols].to_numpy(dtype=float)
        y_6h = forecasting_features.loc[valid_6h, "target_level_6h"].to_numpy(dtype=float)
        X_6h = np.nan_to_num(X_6h, nan=0.0)

        m6 = Ridge(alpha=100.0)
        m6.fit(X_6h, y_6h)

        b6 = ForecastBundle(
            model=m6,
            horizon="6h",
            feature_cols=feat_cols,
            profile=profile,
            model_name="wlm-forecast-6h",
            version="1",
        )
        b6.save(cache_dir / "wlm-forecast-6h")

        # 24h model
        valid_24h = forecasting_features["target_level_24h"].notna()
        X_24h = forecasting_features.loc[valid_24h, feat_cols].to_numpy(dtype=float)
        y_24h = forecasting_features.loc[valid_24h, "target_level_24h"].to_numpy(dtype=float)
        X_24h = np.nan_to_num(X_24h, nan=0.0)

        m24 = Ridge(alpha=100.0)
        m24.fit(X_24h, y_24h)

        b24 = ForecastBundle(
            model=m24,
            horizon="24h",
            feature_cols=feat_cols,
            profile=profile,
            model_name="wlm-forecast-24h",
            version="1",
        )
        b24.save(cache_dir / "wlm-forecast-24h")

        # Anomaly model
        anom_features = build_anomaly_features(grid, raw=raw)
        anom_cols = [
            c
            for c in anom_features.columns
            if c not in ("time", "device_id", "level", "volume_l", "pump_frac", "valid_frac")
        ]
        detector = AnomalyDetector.create(anom_cols, n_estimators=50)
        detector.fit(anom_features)
        detector.calibrate_threshold(anom_features)

        ba = AnomalyBundle(detector=detector, model_name="wlm-anomaly-iforest", version="1")
        ba.save(cache_dir / "wlm-anomaly-iforest")

        return b6, b24, ba


_registry_service: ModelRegistryService | None = None


def get_registry_service() -> ModelRegistryService:
    global _registry_service
    if _registry_service is None:
        _registry_service = ModelRegistryService()
    return _registry_service
