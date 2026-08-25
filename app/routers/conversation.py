"""
Multi-turn conversation endpoint with history management.
"""
from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from app.dependencies import (
    get_api_key_record,
    get_gemma,
    get_guardrails_service,
    set_request_state,
)
from app.models.schemas import (
    ConversationRequest,
    ConversationResponse,
    Message,
    TokenUsage,
)
from app.services.auth import APIKeyRecord
from app.services.gemma import GemmaService
from app.services.guardrails import Guardrails

router = APIRouter(prefix="/api/v1", tags=["Conversation"])

# In-memory conversation store (swap for Redis in production)
_conversations: dict[str, list[Message]] = {}


@router.post(
    "/chat",
    summary="Multi-turn conversation",
    response_model=ConversationResponse,
    responses={
        401: {"description": "Invalid API key"},
        429: {"description": "Rate limit exceeded"},
    },
)
async def chat(
    body: ConversationRequest,
    request: Request,
    record: APIKeyRecord = Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma),
    guardrails: Guardrails = Depends(get_guardrails_service),
):
    set_request_state(request, record)

    conv_id = body.conversation_id or uuid.uuid4().hex

    # Get or create conversation history
    history = _conversations.get(conv_id, [])

    # Validate new messages
    for msg in body.messages:
        guardrails.check_input(msg.content)
        history.append(msg)

    # Trim history to max_history
    if len(history) > body.max_history:
        history = history[-body.max_history:]

    _conversations[conv_id] = history

    # Build prompt from conversation history
    prompt_parts: list[str] = []
    for msg in history:
        role_label = "User" if msg.role == "user" else "Assistant" if msg.role == "model" else "System"
        prompt_parts.append(f"{role_label}: {msg.content}")

    prompt_parts.append("Assistant:")
    full_prompt = "\n".join(prompt_parts)

    # Generate
    t0 = time.time()
    text, usage, _ = await gemma.generate(
        prompt=full_prompt,
        params=body.params,
        system_instruction=body.system_instruction,
    )
    latency_ms = (time.time() - t0) * 1000

    guardrails.check_output(text)

    # Add assistant reply to history
    history.append(Message(role="model", content=text))
    _conversations[conv_id] = history[-body.max_history:]

    return ConversationResponse(
        conversation_id=conv_id,
        reply=text,
        model=gemma._settings.GEMMA_MODEL,
        request_id=request.state.request_id,
        usage=usage,
        message_count=len(history),
        latency_ms=round(latency_ms, 2),
    )


@router.delete(
    "/chat/{conversation_id}",
    summary="Delete conversation history",
    status_code=204,
)
async def delete_conversation(
    conversation_id: str,
    record: APIKeyRecord = Depends(get_api_key_record),
):
    if conversation_id in _conversations:
        del _conversations[conversation_id]
    return None


@router.get(
    "/chat/{conversation_id}",
    summary="Get conversation history",
    response_model=list[Message],
)
async def get_conversation(
    conversation_id: str,
    record: APIKeyRecord = Depends(get_api_key_record),
):
    history = _conversations.get(conversation_id)
    if history is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return history
