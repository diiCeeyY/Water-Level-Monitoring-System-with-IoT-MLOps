"""Model registry resolver and in-memory container for served models (PROJECT_GUIDE.md §17.3)."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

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
    source: str  # 'mlflow' or 'local_cache'


class ModelRegistryService:
    """Manages loading, caching, and atomic swapping of champion models."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._reload = threading.Lock()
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
        with self._reload:
            return self._load_generation()

    def _load_generation(self) -> LoadedModelContainer:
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
                    destination = Path(staging) / name
                    destination.mkdir()
                    local_path = mlflow.artifacts.download_artifacts(
                        artifact_uri=f"models:/{name}/{mv.version}",
                        dst_path=str(destination),
                    )
                    return mv.version, Path(local_path)

                try:
                    with tempfile.TemporaryDirectory(dir=cache_dir) as staging:
                        v6, p6 = _load_mlflow_model("wlm-forecast-6h")
                        loaded_6h = ForecastBundle.load(p6)
                        loaded_6h.version = str(v6)

                        v24, p24 = _load_mlflow_model("wlm-forecast-24h")
                        loaded_24h = ForecastBundle.load(p24)
                        loaded_24h.version = str(v24)

                        va, pa = _load_mlflow_model("wlm-anomaly-iforest")
                        loaded_anom = AnomalyBundle.load(pa)
                        loaded_anom.version = str(va)

                        generation = uuid.uuid4().hex
                        ready = Path(staging) / generation
                        ready.mkdir()
                        for bundle, artifact, expected in (
                            (loaded_6h, p6, "wlm-forecast-6h"),
                            (loaded_24h, p24, "wlm-forecast-24h"),
                            (loaded_anom, pa, "wlm-anomaly-iforest"),
                        ):
                            if (
                                bundle.model_name != expected
                                or client.get_model_version_by_alias(expected, "champion").version
                                != bundle.version
                            ):
                                raise RuntimeError("Bundle identity or alias changed during reload")
                            destination = ready / expected
                            shutil.copytree(artifact, destination)
                            metadata = destination / "metadata.json"
                            info = json.loads(metadata.read_text())
                            info["version"] = bundle.version
                            metadata.write_text(json.dumps(info))
                        ready.rename(cache_dir / generation)
                        pointer = Path(staging) / "current"
                        pointer.write_text(generation)
                        pointer.replace(cache_dir / "current")
                    source = "mlflow"
                    logger.info("Successfully loaded champion models from MLflow")
                except Exception as mlf_err:
                    # Never combine a partially downloaded generation with the fallback.
                    loaded_6h = loaded_24h = loaded_anom = None
                    logger.info(
                        "Could not resolve champion models in MLflow (%s); using local cache",
                        mlf_err,
                    )
            except Exception as exc:
                logger.info("MLflow client failure: %s", exc)
        else:
            logger.info("MLflow server not reachable; using local cache")

        if source != "mlflow" and self.is_loaded and self.get_container().source == "mlflow":
            raise RuntimeError("Registry refresh failed. Keeping the active MLflow models.")

        if source != "mlflow" and (cache_dir / "current").is_file():
            generation = (cache_dir / "current").read_text().strip()
            if uuid.UUID(hex=generation).hex != generation:
                raise ValueError("Invalid model cache generation.")
            cache_dir = cache_dir / generation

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

        missing_models = [
            name
            for name, model in (
                ("wlm-forecast-6h", loaded_6h),
                ("wlm-forecast-24h", loaded_24h),
                ("wlm-anomaly-iforest", loaded_anom),
            )
            if model is None
        ]
        if loaded_6h is None or loaded_24h is None or loaded_anom is None:
            raise FileNotFoundError(
                "No champion or approved local-cache bundle is available for: "
                + ", ".join(missing_models)
            )

        new_container = LoadedModelContainer(
            forecast_6h=loaded_6h,
            forecast_24h=loaded_24h,
            anomaly=loaded_anom,
            loaded_at=datetime.now(timezone.utc),
            source=source,
        )

        with self._lock:
            self._container = new_container

        logger.info(
            "Models loaded from %s: 6h=%s 24h=%s anomaly=%s",
            source,
            loaded_6h.version,
            loaded_24h.version,
            loaded_anom.version,
        )
        return new_container


_registry_service: ModelRegistryService | None = None


def get_registry_service() -> ModelRegistryService:
    global _registry_service
    if _registry_service is None:
        _registry_service = ModelRegistryService()
    return _registry_service
