"""
In-memory response cache with TTL and LRU eviction.

Thread-safe via asyncio locks. Swap for Redis in production.
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from collections import OrderedDict
from typing import Any, Optional

from app.config import Settings, get_settings


class TTLCache:
    """
    In-memory cache with per-entry TTL and max-size LRU eviction.
    Key = SHA-256 of the serialized request.
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def size(self) -> int:
        return len(self._store)

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = "|".join(str(p) for p in parts)
        return hashlib.sha256(raw.encode()).hexdigest()

    async def get(self, key: str) -> Optional[Any]:
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            value, expires_at = entry
            if time.time() > expires_at:
                self._store.pop(key, None)
                self._misses += 1
                return None

            # Move to end (most recently used)
            self._store.move_to_end(key)
            self._hits += 1
            return value

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ttl = ttl or self._settings.CACHE_TTL
        async with self._lock:
            # Evict oldest if at capacity
            while len(self._store) >= self._settings.CACHE_MAX_SIZE:
                self._store.popitem(last=False)

            self._store[key] = (value, time.time() + ttl)
            self._store.move_to_end(key)

    async def invalidate(self, key: str) -> bool:
        async with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    async def clear(self) -> int:
        async with self._lock:
            count = len(self._store)
            self._store.clear()
            self._hits = 0
            self._misses = 0
            return count

    async def cleanup(self) -> int:
        """Remove all expired entries. Returns count removed."""
        now = time.time()
        async with self._lock:
            expired = [
                k for k, (_, exp) in self._store.items() if now > exp
            ]
            for k in expired:
                del self._store[k]
            return len(expired)


# Singleton
_cache: Optional[TTLCache] = None


def get_cache() -> TTLCache:
    global _cache
    if _cache is None:
        _cache = TTLCache()
    return _cache
