"""FastAPI application entrypoint (PROJECT_GUIDE.md §17.4)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from wlm.serving.registry import get_registry_service
from wlm.serving.routes import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context: load champion models on startup."""
    logger.info("Initializing WLM FastAPI inference server...")
    try:
        registry = get_registry_service()
        registry.load_champion_models()
        logger.info("Champion models loaded successfully on startup.")
    except Exception as exc:
        logger.error("Failed to load champion models on startup: %s", exc)

    yield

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
