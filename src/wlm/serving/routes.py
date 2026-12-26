"""FastAPI HTTP route definitions (PROJECT_GUIDE.md §17.2)."""

from __future__ import annotations

import hmac
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status

from wlm.serving.deps import Settings, check_db_connection, get_settings
from wlm.serving.registry import ModelRegistryService, get_registry_service
from wlm.serving.schemas import (
    AnomalyRequest,
    AnomalyResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    ModelsResponse,
    ModelVersionInfo,
    ReadyResponse,
    ReloadResponse,
)
from wlm.serving.service import HistoryRequired, InferenceService, MissingBucket, SensorFault

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Liveness probe: returns 200 as long as the process is alive."""
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadyResponse, tags=["Health"])
def ready(
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReadyResponse:
    """Readiness probe: checks whether models are loaded and DB is reachable."""
    if not registry.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet",
        )

    db_ok = check_db_connection(settings)
    container = registry.get_container()
    degraded = not db_ok or container.source != "mlflow"

    return ReadyResponse(
        status="ready",
        models_loaded=True,
        database_reachable=db_ok,
        degraded=degraded,
    )


@router.get("/v1/models", response_model=ModelsResponse, tags=["Models"])
def get_models(
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> ModelsResponse:
    """List currently served champion models, versions, and feature hashes."""
    if not registry.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet",
        )

    container = registry.get_container()
    m6 = container.forecast_6h
    m24 = container.forecast_24h
    ma = container.anomaly

    models = [
        ModelVersionInfo(
            model=m6.model_name,
            version=m6.version,
            horizon_h=6,
            feature_set_hash=m6.feature_set_hash,
            loaded_at=container.loaded_at,
        ),
        ModelVersionInfo(
            model=m24.model_name,
            version=m24.version,
            horizon_h=24,
            feature_set_hash=m24.feature_set_hash,
            loaded_at=container.loaded_at,
        ),
        ModelVersionInfo(
            model=ma.model_name,
            version=ma.version,
            horizon_h=None,
            feature_set_hash="iforest_16f",
            loaded_at=container.loaded_at,
        ),
    ]
    return ModelsResponse(models=models)


@router.post("/v1/forecast", response_model=ForecastResponse, tags=["Inference"])
def post_forecast(
    req: ForecastRequest,
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ForecastResponse:
    """Generate 6h and 24h water level forecasts and remaining autonomy."""
    if not registry.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet",
        )

    service = InferenceService(registry, settings)
    try:
        return service.generate_forecast(req.device_id, as_of=req.as_of)
    except HistoryRequired as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "insufficient_history",
                "message": str(exc),
                "recurring_low": exc.risk,
            },
        ) from exc
    except SensorFault as exc:
        raise HTTPException(
            status_code=409,
            detail={"reason": "sensor_fault", "data_quality": exc.quality.model_dump()},
        ) from exc
    except MissingBucket as exc:
        raise HTTPException(
            status_code=409, detail={"reason": "missing_bucket", "message": str(exc)}
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )


@router.post("/v1/anomaly", response_model=AnomalyResponse, tags=["Inference"])
def post_anomaly(
    req: AnomalyRequest,
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AnomalyResponse:
    """Generate anomaly score, decision, and rule-based fault diagnosis."""
    if not registry.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet",
        )

    service = InferenceService(registry, settings)
    try:
        return service.generate_anomaly(req.device_id, as_of=req.as_of)
    except (HistoryRequired, MissingBucket) as exc:
        reason = "insufficient_history" if isinstance(exc, HistoryRequired) else "missing_bucket"
        raise HTTPException(
            status_code=409, detail={"reason": reason, "message": str(exc)}
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )


@router.post("/admin/reload", response_model=ReloadResponse, tags=["Admin"])
def reload_models(
    x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None,
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)] = None,
    settings: Annotated[Settings, Depends(get_settings)] = None,
) -> ReloadResponse:
    """Atomically reload champion models from MLflow registry or local cache."""
    expected_token = settings.admin_token
    token_is_placeholder = expected_token.strip().casefold() == "changeme"
    if (
        not expected_token.strip()
        or token_is_placeholder
        or not x_admin_token
        or not hmac.compare_digest(
            x_admin_token.encode("utf-8"),
            expected_token.encode("utf-8"),
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Token",
        )

    container = registry.load_champion_models()
    reloaded_names = [
        f"{container.forecast_6h.model_name}:v{container.forecast_6h.version}",
        f"{container.forecast_24h.model_name}:v{container.forecast_24h.version}",
        f"{container.anomaly.model_name}:v{container.anomaly.version}",
    ]
    return ReloadResponse(status="reloaded", reloaded=reloaded_names)
