"""
Admin endpoints: usage stats, metrics, cache management.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse

from app.config import get_settings
from app.dependencies import get_api_key_record
from app.models.schemas import QueueStatus, UsageStats
from app.middleware.metrics import collector
from app.services.cache import TTLCache, get_cache as get_cache_service
from app.services.gemma import GemmaService, get_gemma_service
from app.services.queue import RequestQueue, get_queue

router = APIRouter(prefix="/admin", tags=["Admin"])

_start_time = time.time()


@router.get(
    "/stats",
    summary="Usage statistics",
    response_model=UsageStats,
)
async def usage_stats(
    record=Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma_service),
    cache: TTLCache = Depends(get_cache_service),
    queue: RequestQueue = Depends(get_queue),
):
    return UsageStats(
        total_requests=collector.total_requests,
        total_tokens=gemma.stats.get("total_requests", 0),
        avg_latency_ms=round(collector.avg_latency, 2),
        error_rate=round(
            collector.total_errors / max(collector.total_requests, 1), 4
        ),
        requests_by_endpoint={},  # populate from collector
        requests_by_tier={},
        cache_hit_rate=round(cache.hit_rate, 4),
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@router.get(
    "/queue",
    summary="Queue status",
    response_model=QueueStatus,
)
async def queue_status(record=Depends(get_api_key_record)):
    queue = get_queue()
    return QueueStatus(**queue.status)


@router.post(
    "/cache/clear",
    summary="Clear response cache",
)
async def clear_cache(record=Depends(get_api_key_record)):
    cache = get_cache_service()
    count = await cache.clear()
    return {"cleared": count}


@router.get(
    "/circuit-breaker",
    summary="Circuit breaker status",
)
async def circuit_breaker_status(
    record=Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma_service),
):
    return {
        "state": gemma._breaker.state.value,
        "failure_count": gemma._breaker._failure_count,
        "failure_threshold": gemma._breaker.failure_threshold,
        "cooldown_seconds": gemma._breaker.cooldown_seconds,
    }
