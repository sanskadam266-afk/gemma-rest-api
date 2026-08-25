"""
Custom exception hierarchy.

Every domain error maps to a clean HTTP response via the handlers
registered in main.py.
"""
from __future__ import annotations

from typing import Any


class APIError(Exception):
    """Base exception for all API errors."""

    status_code: int = 500
    detail: str = "Internal server error"

    def __init__(self, detail: str | None = None, extra: Any = None):
        self.detail = detail or self.__class__.detail
        self.extra = extra
        super().__init__(self.detail)


class AuthenticationError(APIError):
    status_code = 401
    detail = "Invalid or missing API key"


class AuthorizationError(APIError):
    status_code = 403
    detail = "Insufficient permissions"


class RateLimitError(APIError):
    status_code = 429
    detail = "Rate limit exceeded"


class ValidationError(APIError):
    status_code = 422
    detail = "Request validation failed"


class UpstreamError(APIError):
    status_code = 502
    detail = "Upstream LLM service error"


class CircuitOpenError(APIError):
    status_code = 503
    detail = "Service temporarily unavailable (circuit breaker open)"


class GuardrailError(APIError):
    status_code = 400
    detail = "Request blocked by content guardrails"


class CacheError(APIError):
    status_code = 500
    detail = "Cache operation failed"


class QueueFullError(APIError):
    status_code = 503
    detail = "Request queue is full"


class ModelNotConfiguredError(APIError):
    status_code = 500
    detail = "LLM model is not configured"
