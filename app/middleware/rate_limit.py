"""
Token-bucket rate limiter middleware.

Rate limits are per-IP by default, with tier-based overrides when
the user has been authenticated earlier in the middleware chain.
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import get_settings


class TokenBucket:
    __slots__ = ("capacity", "tokens", "refill_rate", "last_refill")

    def __init__(self, capacity: int, refill_rate: float):
        self.capacity = capacity
        self.tokens = float(capacity)
        self.refill_rate = refill_rate  # tokens per second
        self.last_refill = time.time()

    def consume(self, n: int = 1) -> bool:
        now = time.time()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

        if self.tokens >= n:
            self.tokens -= n
            return True
        return False

    @property
    def retry_after(self) -> float:
        if self.tokens >= 1:
            return 0.0
        return max(0.0, (1 - self.tokens) / self.refill_rate)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Applies token-bucket rate limiting.

    Reads tier from request.state.tier (set by auth middleware) if available,
    otherwise falls back to the IP-based default.
    """

    # Paths that bypass rate limiting
    _EXEMPT_PATHS = {"/health", "/readiness", "/docs", "/openapi.json", "/redoc"}

    def __init__(self, app: Any = None):
        super().__init__(app)
        self._buckets: dict[str, TokenBucket] = defaultdict(
            lambda: TokenBucket(self._default_capacity, self._default_refill)
        )
        self._settings = get_settings()
        # Default: free tier limits
        self._default_capacity = self._settings.RATE_LIMIT_FREE
        self._default_refill = self._settings.RATE_LIMIT_FREE / 60.0

    async def dispatch(self, request: Request, call_next):
        # Exempt paths
        if request.url.path in self._EXEMPT_PATHS:
            return await call_next(request)

        # Skip if health check or docs
        if request.url.path.startswith("/docs") or request.url.path.startswith("/redoc"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"

        # Determine rate limit for this client
        tier = getattr(request.state, "tier", None)
        if tier:
            limit = self._settings.rate_limit_for(tier)
        else:
            limit = self._default_capacity

        bucket_key = f"{client_ip}:{tier or 'default'}"
        bucket = self._buckets[bucket_key]

        # Adjust bucket capacity if tier changed
        if bucket.capacity != limit:
            bucket.capacity = limit
            bucket.refill_rate = limit / 60.0

        if not bucket.consume():
            retry_after = bucket.retry_after
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limit_exceeded",
                    "detail": f"Rate limit of {limit} requests/minute exceeded",
                    "retry_after_seconds": round(retry_after, 1),
                },
                headers={
                    "Retry-After": str(int(retry_after) + 1),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)

        # Add rate limit headers
        remaining = max(0, int(bucket.tokens))
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)

        return response
