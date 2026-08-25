"""
Shared FastAPI dependencies.

Use with `Depends()` to inject auth, services, etc.
"""
from __future__ import annotations

from typing import Optional

from fastapi import Depends, Header, Request

from app.config import APITier, get_settings
from app.services.auth import APIKeyRecord, get_auth_service
from app.services.cache import TTLCache, get_cache
from app.services.gemma import GemmaService, get_gemma_service
from app.services.guardrails import Guardrails, get_guardrails
from app.services.queue import RequestQueue, get_queue


async def get_api_key_record(
    x_api_key: Optional[str] = Header(default=None),
) -> APIKeyRecord:
    """Authenticate via X-API-Key header and return the key record."""
    auth = get_auth_service()
    return auth.authenticate(x_api_key)


def get_current_tier(
    record: APIKeyRecord = Depends(get_api_key_record),
) -> APITier:
    return record.tier


async def get_gemma() -> GemmaService:
    return get_gemma_service()


async def get_cache_service() -> TTLCache:
    return get_cache()


async def get_guardrails_service() -> Guardrails:
    return get_guardrails()


async def get_request_queue() -> RequestQueue:
    return get_queue()


def set_request_state(request: Request, record: APIKeyRecord) -> None:
    """Attach auth info to request state for downstream use."""
    request.state.tier = record.tier.value
    request.state.key_id = record.key_id
    request.state.key_name = record.name
