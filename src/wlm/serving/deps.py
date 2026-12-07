"""Configuration and database dependencies for the serving layer."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pydantic import Field
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Runtime configuration for FastAPI inference service."""

    model_config = {"extra": "ignore", "env_file": ".env"}

    postgres_user: str = Field(default="postgres", alias="POSTGRES_USER")
    postgres_password: str = Field(default="postgres", alias="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="water_monitoring", alias="POSTGRES_DB")
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5433, alias="POSTGRES_PORT")

    mlflow_tracking_uri: str = Field(default="http://localhost:5000", alias="MLFLOW_TRACKING_URI")
    model_cache_dir: str = Field(default="models/serving_cache", alias="MODEL_CACHE_DIR")
    admin_token: str = Field(default="", alias="API_ADMIN_TOKEN")
    data_fallback_path: str = Field(
        default="data/raw/historical_90d.parquet", alias="DATA_FALLBACK_PATH"
    )

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def check_db_connection(settings: Settings | None = None) -> bool:
    """Check whether TimescaleDB is reachable."""
    s = settings or get_settings()
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(s.database_url, connect_args={"connect_timeout": 2})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.debug("Database unreachable: %s", exc)
        return False


def fetch_recent_telemetry(
    device_id: str,
    as_of: datetime | None = None,
    *,
    days: float = 8.0,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Fetch raw telemetry for device_id up to as_of (default 8 days window).

    Attempts TimescaleDB first; falls back to parquet file if DB is empty or unreachable.
    """
    s = settings or get_settings()
    target_time = as_of or datetime.now(timezone.utc)
    if target_time.tzinfo is None:
        target_time = target_time.replace(tzinfo=timezone.utc)

    start_time = target_time - pd.Timedelta(days=days)

    # 1. Attempt TimescaleDB query
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(s.database_url, connect_args={"connect_timeout": 2})
        query = text(
            """
            SELECT time AS ts, device_id, distance_cm, level_pct, volume_l, pump_on, sensor_ok, rssi
            FROM measurements
            WHERE device_id = :device_id
              AND time >= :start_time
              AND time <= :target_time
            ORDER BY time ASC
            """
        )
        with engine.connect() as conn:
            df = pd.read_sql(
                query,
                conn,
                params={
                    "device_id": device_id,
                    "start_time": start_time,
                    "target_time": target_time,
                },
            )
        if len(df) >= 100:
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df
    except Exception as exc:
        logger.debug("Could not fetch telemetry from DB: %s; trying parquet fallback", exc)

    # 2. Fallback to parquet file if available
    fallback_path = Path(s.data_fallback_path)
    if fallback_path.exists():
        raw = pd.read_parquet(fallback_path)
        raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
        dev_mask = raw["device_id"] == device_id
        time_mask = raw["ts"].le(target_time) & raw["ts"].ge(start_time)
        sub = raw[dev_mask & time_mask].sort_values("ts").reset_index(drop=True)
        if not sub.empty:
            return sub

        # If window before target_time is empty, take the latest 8 days in the file
        latest_t = raw["ts"].max()
        alt_sub = (
            raw[dev_mask & raw["ts"].ge(latest_t - pd.Timedelta(days=days))]
            .sort_values("ts")
            .reset_index(drop=True)
        )
        return alt_sub

    return pd.DataFrame(
        columns=[
            "ts",
            "device_id",
            "distance_cm",
            "level_pct",
            "volume_l",
            "pump_on",
            "sensor_ok",
            "rssi",
        ]
    )
