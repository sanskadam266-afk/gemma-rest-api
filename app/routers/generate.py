"""
Core text generation endpoints (non-streaming and streaming).
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.dependencies import (
    get_api_key_record,
    get_cache_service,
    get_gemma,
    get_guardrails_service,
    set_request_state,
)
from app.models.schemas import (
    GenerateRequest,
    GenerateResponse,
    TokenUsage,
    StreamChunk,
)
from app.services.auth import APIKeyRecord
from app.services.cache import TTLCache
from app.services.gemma import GemmaService
from app.services.guardrails import Guardrails

import json

router = APIRouter(prefix="/api/v1", tags=["Generation"])


@router.post(
    "/generate",
    summary="Generate text",
    responses={
        200: {"description": "Generated text (JSON)", "model": GenerateResponse},
        200: {"description": "Streaming tokens (SSE)", "content": {"text/event-stream": {}}},
        401: {"description": "Invalid API key"},
        429: {"description": "Rate limit exceeded"},
        502: {"description": "Upstream LLM error"},
        503: {"description": "Circuit breaker open"},
    },
)
async def generate(
    body: GenerateRequest,
    request: Request,
    record: APIKeyRecord = Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma),
    cache: TTLCache = Depends(get_cache_service),
    guardrails: Guardrails = Depends(get_guardrails_service),
):
    set_request_state(request, record)

    # Guardrails
    guardrails.check_input(body.prompt)

    # Streaming shortcut
    if body.stream:
        return await _stream_response(body, record, gemma, guardrails, request)

    # Cache lookup
    if body.cache and gemma.is_ready:
        cache_key = TTLCache.make_key(
            body.prompt,
            body.params.model_dump_json(),
            body.system_instruction or "",
        )
        cached = await cache.get(cache_key)
        if cached is not None:
            cached["cached"] = True
            cached["request_id"] = request.state.request_id
            return GenerateResponse(**cached)

    # Generate
    t0 = time.time()
    text, usage, finish_reason = await gemma.generate(
        prompt=body.prompt,
        params=body.params,
        system_instruction=body.system_instruction,
    )
    latency_ms = (time.time() - t0) * 1000

    # Output guardrails
    guardrails.check_output(text)

    result = {
        "text": text,
        "model": gemma._settings.GEMMA_MODEL,
        "request_id": request.state.request_id,
        "finish_reason": finish_reason,
        "usage": usage,
        "cached": False,
        "latency_ms": round(latency_ms, 2),
    }

    # Populate cache
    if body.cache and gemma.is_ready:
        cache_key = TTLCache.make_key(
            body.prompt,
            body.params.model_dump_json(),
            body.system_instruction or "",
        )
        await cache.set(cache_key, result)

    return GenerateResponse(**result)


async def _stream_response(
    body: GenerateRequest,
    record: APIKeyRecord,
    gemma: GemmaService,
    guardrails: Guardrails,
    request: Request,
):
    """SSE streaming response generator."""

    async def event_generator():
        async for token in gemma.generate_stream(
            prompt=body.prompt,
            params=body.params,
            system_instruction=body.system_instruction,
        ):
            chunk = StreamChunk(
                token=token,
                request_id=request.state.request_id,
            )
            yield f"data: {chunk.model_dump_json()}\n\n"

        # Final chunk with usage info
        final = StreamChunk(
            token="",
            request_id=request.state.request_id,
            is_final=True,
            usage=TokenUsage(),
        )
        yield f"data: {final.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Request-ID": request.state.request_id,
        },
    )
