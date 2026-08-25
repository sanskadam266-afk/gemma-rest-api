"""
Specialized text processing endpoints: summarize, translate, explain.
Each wraps a carefully crafted system prompt around the Gemma model.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request

from app.dependencies import (
    get_api_key_record,
    get_gemma,
    get_guardrails_service,
    set_request_state,
)
from app.models.schemas import (
    ExplainRequest,
    SummarizeRequest,
    TextResponse,
    TranslateRequest,
)
from app.services.auth import APIKeyRecord
from app.services.gemma import GemmaService
from app.services.guardrails import Guardrails

router = APIRouter(prefix="/api/v1", tags=["Specialized"])

# ── System prompts ───────────────────────────────────────

SUMMARIZE_PROMPTS = {
    "concise": (
        "You are an expert summarizer. Provide a concise, accurate summary "
        "of the following text in {max_length} words or fewer. Focus on "
        "key facts and main ideas. Do not add opinions or filler."
    ),
    "detailed": (
        "You are an expert summarizer. Provide a detailed summary of the "
        "following text in approximately {max_length} words. Cover all main "
        "points, supporting details, and conclusions."
    ),
    "bullet_points": (
        "You are an expert summarizer. Summarize the following text as "
        "bullet points (5-15 points). Each point should be one clear "
        "sentence capturing a key idea. Use the format: • point"
    ),
    "tldr": (
        "You are an expert summarizer. Give a one-sentence TL;DR of the "
        "following text. Be extremely concise — maximum 30 words."
    ),
}

TRANSLATE_PROMPT = (
    "You are an expert translator. Translate the following text "
    "into {target_lang}.{source_hint} Preserve the original meaning, "
    "tone, and formatting. If asked to preserve formatting, maintain "
    "markdown, lists, and paragraph structure."
)

EXPLAIN_PROMPTS = {
    "beginner": (
        "You are a friendly teacher. Explain the following concept to a "
        "complete beginner. Use simple language, avoid jargon, and use "
        "everyday analogies. Keep it under 300 words."
    ),
    "intermediate": (
        "You are a knowledgeable teacher. Explain the following concept "
        "to someone with basic domain knowledge. Be clear and precise, "
        "using appropriate terminology. Keep it under 500 words."
    ),
    "advanced": (
        "You are a technical expert. Provide an in-depth, advanced "
        "explanation of the following concept. Include technical details, "
        "edge cases, and nuances. Assume the reader has deep expertise."
    ),
    "eli5": (
        "Explain the following concept as if explaining to a 5-year-old. "
        "Use only the simplest words and concrete examples. Keep it "
        "short and fun."
    ),
}


async def _run_specialized(
    prompt: str,
    system: str,
    params,
    request: Request,
    record: APIKeyRecord,
    gemma: GemmaService,
    guardrails: Guardrails,
) -> TextResponse:
    guardrails.check_input(prompt)

    t0 = time.time()
    text, usage, _ = await gemma.generate(
        prompt=prompt,
        params=params,
        system_instruction=system,
    )
    latency_ms = (time.time() - t0) * 1000

    guardrails.check_output(text)

    return TextResponse(
        text=text,
        model=gemma._settings.GEMMA_MODEL,
        request_id=request.state.request_id,
        usage=usage,
        latency_ms=round(latency_ms, 2),
    )


# ── Summarize ────────────────────────────────────────────

@router.post(
    "/summarize",
    summary="Summarize text",
    response_model=TextResponse,
)
async def summarize(
    body: SummarizeRequest,
    request: Request,
    record: APIKeyRecord = Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma),
    guardrails: Guardrails = Depends(get_guardrails_service),
):
    set_request_state(request, record)

    system = SUMMARIZE_PROMPTS.get(body.style, SUMMARIZE_PROMPTS["concise"])
    system = system.format(max_length=body.max_length)

    return await _run_specialized(body.text, system, body.params, request, record, gemma, guardrails)


# ── Translate ────────────────────────────────────────────

@router.post(
    "/translate",
    summary="Translate text",
    response_model=TextResponse,
)
async def translate(
    body: TranslateRequest,
    request: Request,
    record: APIKeyRecord = Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma),
    guardrails: Guardrails = Depends(get_guardrails_service),
):
    set_request_state(request, record)

    source_hint = ""
    if body.source_language:
        source_hint = f" The source language is {body.source_language}."
    if body.preserve_formatting:
        source_hint += " Preserve the original formatting."

    system = TRANSLATE_PROMPT.format(
        target_lang=body.target_language,
        source_hint=source_hint,
    )

    return await _run_specialized(body.text, system, body.params, request, record, gemma, guardrails)


# ── Explain ──────────────────────────────────────────────

@router.post(
    "/explain",
    summary="Explain a concept",
    response_model=TextResponse,
)
async def explain(
    body: ExplainRequest,
    request: Request,
    record: APIKeyRecord = Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma),
    guardrails: Guardrails = Depends(get_guardrails_service),
):
    set_request_state(request, record)

    system = EXPLAIN_PROMPTS.get(body.level, EXPLAIN_PROMPTS["intermediate"])
    if body.include_examples:
        system += " Include 1-2 concrete examples to illustrate."

    return await _run_specialized(body.text, system, body.params, request, record, gemma, guardrails)
