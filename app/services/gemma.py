"""
Gemma LLM service with circuit breaker, retries, and streaming.

The circuit breaker transitions:
  CLOSED → OPEN      (after consecutive failures)
  OPEN   → HALF_OPEN (after cooldown)
  HALF_OPEN → CLOSED (on success)  or  HALF_OPEN → OPEN (on failure)
"""
from __future__ import annotations

import asyncio
import json
import time
from enum import Enum
from typing import Any, AsyncIterator, Optional

import httpx

from app.config import Settings, get_settings
from app.exceptions import CircuitOpenError, ModelNotConfiguredError, UpstreamError
from app.models.schemas import FinishReason, GenerationParams, TokenUsage


class CircuitState(str, Enum):
    closed = "closed"
    open = "open"
    half_open = "half_open"


class CircuitBreaker:
    """Simple in-memory circuit breaker."""

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
    ):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._state = CircuitState.closed
        self._failure_count = 0
        self._last_failure_time = 0.0

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.open:
            if time.time() - self._last_failure_time >= self.cooldown_seconds:
                self._state = CircuitState.half_open
        return self._state

    def record_success(self) -> None:
        self._failure_count = 0
        self._state = CircuitState.closed

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.open

    def allow_request(self) -> bool:
        state = self.state
        return state in (CircuitState.closed, CircuitState.half_open)


class GemmaService:
    """Handles all communication with the upstream Gemma API."""

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._client: Optional[httpx.AsyncClient] = None
        self._breaker = CircuitBreaker(failure_threshold=5, cooldown_seconds=30)
        self._stats = {
            "total_requests": 0,
            "total_errors": 0,
            "total_upstream_time": 0.0,
        }

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                self._settings.GEMMA_TIMEOUT,
                connect=self._settings.GEMMA_CONNECT_TIMEOUT,
            ),
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()

    @property
    def is_ready(self) -> bool:
        return self._client is not None and bool(self._settings.GEMMA_API_KEY)

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    # ── Core generation ──────────────────────────────────

    async def generate(
        self,
        prompt: str,
        params: GenerationParams | None = None,
        system_instruction: str | None = None,
    ) -> tuple[str, TokenUsage, FinishReason]:
        """Non-streaming generation. Returns (text, usage, finish_reason)."""
        if not self.is_ready:
            raise ModelNotConfiguredError()

        if not self._breaker.allow_request():
            raise CircuitOpenError(
                detail="LLM circuit breaker is open – retry shortly"
            )

        params = params or GenerationParams()
        payload = self._build_payload(prompt, params, system_instruction)

        retries = self._settings.GEMMA_MAX_RETRIES
        last_error: Exception | None = None

        for attempt in range(retries + 1):
            try:
                t0 = time.time()
                resp = await self._client.post(  # type: ignore[union-attr]
                    self._settings.gemma_url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self._settings.GEMMA_API_KEY,
                    },
                    json=payload,
                )
                elapsed = (time.time() - t0) * 1000

                if resp.status_code == 200:
                    self._breaker.record_success()
                    data = resp.json()
                    return self._parse_response(data, elapsed)

                # Retry on 5xx, fail fast on 4xx
                if 500 <= resp.status_code < 600 and attempt < retries:
                    wait = min(2 ** attempt, 10)
                    await asyncio.sleep(wait)
                    continue

                self._breaker.record_failure()
                self._stats["total_errors"] += 1
                raise UpstreamError(
                    detail=f"Gemma API returned {resp.status_code}",
                    extra=resp.text[:500],
                )

            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_error = exc
                self._stats["total_errors"] += 1
                if attempt < retries:
                    await asyncio.sleep(min(2 ** attempt, 10))
                    continue
                self._breaker.record_failure()
                raise UpstreamError(
                    detail=f"Connection to Gemma failed: {exc}"
                ) from exc

        raise UpstreamError(detail="Max retries exceeded") from last_error

    # ── Streaming ────────────────────────────────────────

    async def generate_stream(
        self,
        prompt: str,
        params: GenerationParams | None = None,
        system_instruction: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield tokens as they arrive from the upstream SSE stream."""
        if not self.is_ready:
            raise ModelNotConfiguredError()

        if not self._breaker.allow_request():
            raise CircuitOpenError()

        params = params or GenerationParams()
        payload = self._build_payload(prompt, params, system_instruction)

        try:
            async with self._client.stream(  # type: ignore[union-attr]
                "POST",
                self._settings.gemma_stream_url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._settings.GEMMA_API_KEY,
                },
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    self._breaker.record_failure()
                    raise UpstreamError(
                        detail=f"Gemma stream error {resp.status_code}"
                    )

                self._breaker.record_success()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        text = (
                            chunk.get("candidates", [{}])[0]
                            .get("content", {})
                            .get("parts", [{}])[0]
                            .get("text", "")
                        )
                        if text:
                            yield text
                    except (json.JSONDecodeError, IndexError, KeyError):
                        continue

        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            self._breaker.record_failure()
            raise UpstreamError(
                detail=f"Stream connection failed: {exc}"
            ) from exc

    # ── Helpers ──────────────────────────────────────────

    def _build_payload(
        self,
        prompt: str,
        params: GenerationParams,
        system_instruction: str | None,
    ) -> dict[str, Any]:
        contents: list[dict] = []

        if system_instruction:
            contents.append({
                "role": "user",
                "parts": [{"text": system_instruction}],
            })
            contents.append({
                "role": "model",
                "parts": [{"text": "Understood. I will follow these instructions."}],
            })

        contents.append({"parts": [{"text": prompt}]})

        gen_config: dict[str, Any] = {
            "temperature": params.temperature,
            "maxOutputTokens": params.max_tokens,
            "topP": params.top_p,
        }
        if params.top_k is not None:
            gen_config["topK"] = params.top_k
        if params.stop_sequences:
            gen_config["stopSequences"] = params.stop_sequences
        if params.candidate_count > 1:
            gen_config["candidateCount"] = params.candidate_count

        return {
            "contents": contents,
            "generationConfig": gen_config,
        }

    def _parse_response(
        self, data: dict, latency_ms: float
    ) -> tuple[str, TokenUsage, FinishReason]:
        try:
            candidate = data["candidates"][0]
            text = candidate["content"]["parts"][0]["text"]
            finish = candidate.get("finishReason", "STOP")
        except (KeyError, IndexError) as exc:
            raise UpstreamError(
                detail="Malformed response from Gemma",
                extra=str(data)[:500],
            ) from exc

        usage_meta = data.get("usageMetadata", {})
        usage = TokenUsage(
            prompt_tokens=usage_meta.get("promptTokenCount", 0),
            completion_tokens=usage_meta.get("candidatesTokenCount", 0),
            total_tokens=usage_meta.get("totalTokenCount", 0),
        )

        finish_map = {
            "STOP": FinishReason.stop,
            "MAX_TOKENS": FinishReason.max_tokens,
            "SAFETY": FinishReason.safety,
        }
        finish_reason = finish_map.get(finish, FinishReason.unknown)

        self._stats["total_requests"] += 1
        self._stats["total_upstream_time"] += latency_ms

        return text, usage, finish_reason


# Singleton
_gemma_service: Optional[GemmaService] = None


def get_gemma_service() -> GemmaService:
    global _gemma_service
    if _gemma_service is None:
        _gemma_service = GemmaService()
    return _gemma_service
