"""FastAPI application entrypoint (PROJECT_GUIDE.md §17.4)."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from wlm.serving.registry import ModelRegistryService, get_registry_service
from wlm.serving.routes import router

logger = logging.getLogger(__name__)


async def _retry_model_load(registry: ModelRegistryService) -> None:
    delay = 2.0
    while not registry.is_loaded:
        await asyncio.sleep(delay)
        if registry.is_loaded:
            return
        try:
            await asyncio.to_thread(registry.load_champion_models)
        except Exception as exc:
            logger.warning("Waiting for champion models: %s", exc)
            delay = min(30.0, delay * 2)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context: load champion models on startup."""
    logger.info("Initializing WLM FastAPI inference server...")
    registry = get_registry_service()
    retry = None
    try:
        await asyncio.to_thread(registry.load_champion_models)
        logger.info("Champion models loaded successfully on startup.")
    except Exception as exc:
        logger.error("Failed to load champion models on startup: %s", exc)
        # Docker can restart the API before MLflow finishes starting.
        retry = asyncio.create_task(_retry_model_load(registry))

    try:
        yield
    finally:
        if retry:
            retry.cancel()
            with suppress(asyncio.CancelledError):
                await retry
        logger.info("Shutting down WLM inference server...")


app = FastAPI(
    title="Water Level Monitoring - ML Inference API",
    description="Serves 6h/24h level forecasts, autonomy estimation, and anomaly detection.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)
