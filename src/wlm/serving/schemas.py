"""Pydantic schemas for the FastAPI inference service (PROJECT_GUIDE.md §17.2)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    """Input payload for /v1/forecast."""

    device_id: str = Field(default="tank-01", min_length=1, description="Device ID")
    as_of: datetime | None = Field(
        default=None, description="Inference time (UTC). None for latest."
    )


class ForecastItem(BaseModel):
    """Single horizon forecast item."""

    horizon_h: int
    target_time: datetime
    pred_level_pct: float
    model: str
    version: str


class AutonomyInfo(BaseModel):
    """Autonomy estimates."""

    rate_h: float
    profile_h: float
    forecast_eta_h: float | None
    critical_pct: float = 15.0
    recurring_low: bool = False


class DataQualityInfo(BaseModel):
    """Data quality indicators."""

    valid_frac_1h: float
    sensor_fault: str | None = None
    low_confidence: bool = False


class ForecastResponse(BaseModel):
    """Response contract for /v1/forecast."""

    device_id: str
    as_of: datetime
    level_now_pct: float
    forecasts: list[ForecastItem]
    autonomy: AutonomyInfo
    data_quality: DataQualityInfo


class AnomalyRequest(BaseModel):
    """Input payload for /v1/anomaly."""

    device_id: str = Field(default="tank-01", min_length=1, description="Device ID")
    as_of: datetime | None = Field(
        default=None, description="Inference time (UTC). None for latest."
    )


class AnomalyResponse(BaseModel):
    """Response contract for /v1/anomaly."""

    device_id: str
    as_of: datetime
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    diagnosis: str
    features: dict[str, float]
    model: str
    version: str


class ModelVersionInfo(BaseModel):
    """Information about a currently loaded model."""

    model: str
    version: str
    horizon_h: int | None = None
    feature_set_hash: str
    loaded_at: datetime


class ModelsResponse(BaseModel):
    """Response contract for /v1/models."""

    models: list[ModelVersionInfo]


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str = "ok"


class ReadyResponse(BaseModel):
    """Readiness probe response."""

    status: str = "ready"
    models_loaded: bool
    database_reachable: bool
    degraded: bool = False


class ReloadResponse(BaseModel):
    """Response contract for /admin/reload."""

    status: str
    reloaded: list[str]
