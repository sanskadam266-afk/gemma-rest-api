"""
All request/response schemas.

Pydantic models validate every boundary in and out of the service.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ── Enums ────────────────────────────────────────────────

class FinishReason(str, Enum):
    stop = "stop"
    max_tokens = "max_tokens"
    safety = "safety"
    unknown = "unknown"


class JobStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class Priority(str, Enum):
    low = "low"
    normal = "normal"
    high = "high"


# ── Auth ─────────────────────────────────────────────────

class APIKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    tier: str = Field("free", pattern=r"^(free|pro|enterprise)$")
    rate_limit_override: Optional[int] = Field(None, ge=1)
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])


class APIKeyInfo(BaseModel):
    key_id: str
    name: str
    tier: str
    created_at: datetime
    last_used: Optional[datetime] = None
    request_count: int = 0


class TokenRequest(BaseModel):
    api_key: str = Field(..., min_length=8)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    expires_in: int
    tier: str


# ── Generation ───────────────────────────────────────────

class GenerationParams(BaseModel):
    """Tunable LLM generation parameters."""
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(512, ge=1, le=8192)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=1, le=100)
    stop_sequences: list[str] = Field(default_factory=list)
    candidate_count: int = Field(1, ge=1, le=4)
    presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20000)
    params: GenerationParams = Field(default_factory=GenerationParams)
    system_instruction: Optional[str] = Field(None, max_length=5000)
    stream: bool = False
    cache: bool = True


class GenerateResponse(BaseModel):
    text: str
    model: str
    request_id: str
    finish_reason: FinishReason = FinishReason.unknown
    usage: TokenUsage
    cached: bool = False
    latency_ms: float = 0.0


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# ── Chat / Conversation ──────────────────────────────────

class Message(BaseModel):
    role: str = Field(..., pattern=r"^(user|model|system)$")
    content: str = Field(..., min_length=1, max_length=20000)
    timestamp: Optional[datetime] = None

    def model_post_init(self, __context: Any) -> None:
        if self.timestamp is None:
            object.__setattr__(self, "timestamp", datetime.now(timezone.utc))


class ConversationRequest(BaseModel):
    conversation_id: Optional[str] = None
    messages: list[Message] = Field(..., min_length=1, max_length=50)
    params: GenerationParams = Field(default_factory=GenerationParams)
    system_instruction: Optional[str] = Field(None, max_length=5000)
    max_history: int = Field(20, ge=1, le=100)


class ConversationResponse(BaseModel):
    conversation_id: str
    reply: str
    model: str
    request_id: str
    usage: TokenUsage
    message_count: int
    latency_ms: float


# ── Specialized endpoints ────────────────────────────────

class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=50000)
    max_length: int = Field(200, ge=50, le=2000)
    style: str = Field("concise", pattern=r"^(concise|detailed|bullet_points|tldr)$")
    params: GenerationParams = Field(default_factory=GenerationParams)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    target_language: str = Field(..., min_length=2, max_length=50)
    source_language: Optional[str] = Field(None, max_length=50)
    preserve_formatting: bool = True
    params: GenerationParams = Field(default_factory=GenerationParams)


class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    level: str = Field("intermediate", pattern=r"^(beginner|intermediate|advanced|eli5)$")
    include_examples: bool = True
    params: GenerationParams = Field(default_factory=GenerationParams)


class TextResponse(BaseModel):
    text: str
    model: str
    request_id: str
    usage: TokenUsage
    latency_ms: float


# ── Batch ────────────────────────────────────────────────

class BatchItem(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    prompt: str = Field(..., min_length=1, max_length=20000)
    params: GenerationParams = Field(default_factory=GenerationParams)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=20)
    priority: Priority = Priority.normal


class BatchResult(BaseModel):
    id: str
    text: Optional[str] = None
    error: Optional[str] = None
    usage: Optional[TokenUsage] = None


class BatchResponse(BaseModel):
    job_id: str
    status: JobStatus
    results: list[BatchResult]
    total_tokens: int
    latency_ms: float


# ── Queue ────────────────────────────────────────────────

class QueueStatus(BaseModel):
    queue_length: int
    processing: int
    max_concurrent: int
    avg_wait_ms: float


# ── Admin / Stats ────────────────────────────────────────

class UsageStats(BaseModel):
    total_requests: int
    total_tokens: int
    avg_latency_ms: float
    error_rate: float
    requests_by_endpoint: dict[str, int]
    requests_by_tier: dict[str, int]
    cache_hit_rate: float
    uptime_seconds: float


class HealthResponse(BaseModel):
    status: str
    version: str
    model: str
    environment: str
    uptime_seconds: float
    checks: dict[str, str]


class ReadinessResponse(BaseModel):
    status: str
    gemma_api: str
    cache: str
    queue: str


# ── Streaming ────────────────────────────────────────────

class StreamChunk(BaseModel):
    """A single token chunk sent via SSE."""
    token: str
    request_id: str
    is_final: bool = False
    usage: Optional[TokenUsage] = None
