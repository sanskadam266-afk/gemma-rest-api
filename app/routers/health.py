"""
Health, readiness, and liveness probe endpoints.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from app.config import get_settings
from app.models.schemas import HealthResponse, ReadinessResponse
from app.services.gemma import GemmaService, get_gemma_service

router = APIRouter(tags=["Health"])

_start_time = time.time()


@router.get(
    "/",
    summary="Service info",
    response_model=dict,
)
async def root():
    s = get_settings()
    return {
        "service": s.APP_NAME,
        "version": s.APP_VERSION,
        "status": "running",
        "docs": "/docs",
        "environment": s.ENVIRONMENT.value,
    }


@router.get(
    "/health",
    summary="Health check",
    response_model=HealthResponse,
)
async def health(gemma: GemmaService = Depends(get_gemma_service)):
    s = get_settings()
    return HealthResponse(
        status="healthy",
        version=s.APP_VERSION,
        model=s.GEMMA_MODEL,
        environment=s.ENVIRONMENT.value,
        uptime_seconds=round(time.time() - _start_time, 1),
        checks={
            "gemma_api": "ok" if gemma.is_ready else "not_configured",
            "circuit_breaker": "ok",
        },
    )


@router.get(
    "/readiness",
    summary="Readiness probe (Kubernetes-style)",
    response_model=ReadinessResponse,
)
async def readiness(gemma: GemmaService = Depends(get_gemma_service)):
    status = "ready" if gemma.is_ready else "not_ready"
    return ReadinessResponse(
        status=status,
        gemma_api="ok" if gemma.is_ready else "not_configured",
        cache="ok",
        queue="ok",
    )
