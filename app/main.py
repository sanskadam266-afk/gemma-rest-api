"""
Gemma REST API – Advanced Production LLM Service v2.0

Architecture:
  app/
  ├── config.py              # Centralized, validated settings
  ├── exceptions.py          # Custom exception hierarchy
  ├── dependencies.py        # FastAPI dependency injection
  ├── main.py                # This file – app factory & lifespan
  ├── models/schemas.py      # All request/response schemas
  ├── routers/               # Route modules
  │   ├── health.py          # /health, /readiness
  │   ├── generate.py        # POST /api/v1/generate (+ SSE streaming)
  │   ├── conversation.py    # POST /api/v1/chat
  │   ├── special.py         # /summarize, /translate, /explain
  │   ├── batch.py           # POST /api/v1/batch
  │   └── admin.py           # /admin/*
  ├── services/              # Business logic
  │   ├── auth.py            # API key auth + JWT
  │   ├── gemma.py           # LLM client with circuit breaker
  │   ├── cache.py           # In-memory TTL cache
  │   ├── guardrails.py      # Input/output content filtering
  │   └── queue.py           # Priority request queue
  └── middleware/
      ├── logging_mw.py      # Structured JSON logging
      ├── rate_limit.py      # Token-bucket rate limiter
      └── metrics.py         # Prometheus-style metrics
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Environment, get_settings
from app.exceptions import APIError
from app.middleware.logging_mw import RequestLoggingMiddleware, setup_logging
from app.middleware.metrics import MetricsMiddleware
from app.middleware.rate_limit import RateLimitMiddleware
from app.routers import admin, batch, conversation, generate, health, special
from app.services.gemma import get_gemma_service
from app.services.queue import get_queue

settings = get_settings()
logger = setup_logging(level="DEBUG" if settings.DEBUG else "INFO")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    logger.info(
        "Starting %s v%s [%s]",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.ENVIRONMENT.value,
    )

    # Start LLM client
    gemma = get_gemma_service()
    await gemma.start()

    # Start request queue consumer
    queue = get_queue()
    await queue.start()

    logger.info("Model: %s | Ready: %s", settings.GEMMA_MODEL, gemma.is_ready)
    logger.info(
        "Rate limits – free: %d | pro: %d | enterprise: %d req/min",
        settings.RATE_LIMIT_FREE,
        settings.RATE_LIMIT_PRO,
        settings.RATE_LIMIT_ENTERPRISE,
    )

    yield

    # Shutdown
    await gemma.close()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Application factory."""
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Production-grade REST API for Google Gemma LLM.\n\n"
            "Features: streaming, conversations, batch processing, "
            "content guardrails, rate limiting, caching, and monitoring."
        ),
        docs_url="/docs" if settings.DEBUG else "/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Middleware stack (order matters: outermost = first to run) ──
    app.add_middleware(MetricsMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(RequestLoggingMiddleware)

    # ── Exception handlers ──────────────────────────────
    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.__class__.__name__,
                "detail": exc.detail,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    # ── Register routers ────────────────────────────────
    app.include_router(health.router)
    app.include_router(generate.router)
    app.include_router(conversation.router)
    app.include_router(special.router)
    app.include_router(batch.router)
    app.include_router(admin.router)

    # ── Metrics endpoint ────────────────────────────────
    from app.middleware.metrics import collector
    from starlette.responses import PlainTextResponse

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return PlainTextResponse(
            collector.to_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.PORT,
        reload=settings.ENVIRONMENT == Environment.development,
        log_level="debug" if settings.DEBUG else "info",
    )
