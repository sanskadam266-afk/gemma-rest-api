"""
Request queue with priority support.

Processes items concurrently with a configurable limit.
Priorities: high > normal > low.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Optional

from app.config import Settings, get_settings
from app.exceptions import QueueFullError


@dataclass(order=True)
class QueueItem:
    priority: int
    created_at: float = field(compare=False)
    item_id: str = field(compare=False, default_factory=lambda: uuid.uuid4().hex[:12])
    payload: Any = field(compare=False, default=None)
    future: asyncio.Future = field(compare=False, default_factory=lambda: asyncio.get_event_loop().create_future())


PRIORITY_MAP = {"high": 0, "normal": 1, "low": 2}


class RequestQueue:
    """
    Async priority queue with bounded concurrency.

    Usage:
        queue = RequestQueue(max_concurrent=5)
        result = await queue.enqueue(payload, priority="normal")
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._max_concurrent = 10
        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._queue: asyncio.PriorityQueue[QueueItem] = asyncio.PriorityQueue()
        self._processing = 0
        self._total_processed = 0
        self._total_wait_ms = 0.0
        self._started = False

    @property
    def queue_length(self) -> int:
        return self._queue.qsize()

    @property
    def processing(self) -> int:
        return self._processing

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def avg_wait_ms(self) -> float:
        return self._total_wait_ms / self._total_processed if self._total_processed else 0

    @property
    def status(self) -> dict:
        return {
            "queue_length": self.queue_length,
            "processing": self._processing,
            "max_concurrent": self._max_concurrent,
            "avg_wait_ms": round(self.avg_wait_ms, 2),
        }

    async def start(self) -> None:
        """Start the consumer loop."""
        if self._started:
            return
        self._started = True
        asyncio.create_task(self._consumer())

    async def _consumer(self) -> None:
        while True:
            item = await self._queue.get()
            async with self._semaphore:
                self._processing += 1
                wait_ms = (time.time() - item.created_at) * 1000
                self._total_wait_ms += wait_ms
                self._total_processed += 1
                try:
                    if item.payload and callable(item.payload):
                        result = await item.payload()
                        if not item.future.done():
                            item.future.set_result(result)
                    else:
                        if not item.future.done():
                            item.future.set_result(item.payload)
                except Exception as exc:
                    if not item.future.done():
                        item.future.set_exception(exc)
                finally:
                    self._processing -= 1
                    self._queue.task_done()

    async def enqueue(
        self,
        payload: Any,
        priority: str = "normal",
        timeout: float = 30.0,
    ) -> Any:
        """Add an item to the queue and wait for the result."""
        if self._queue.qsize() >= 100:
            raise QueueFullError()

        pri = PRIORITY_MAP.get(priority, 1)
        item = QueueItem(
            priority=pri,
            created_at=time.time(),
            payload=payload,
        )

        await self._queue.put(item)

        try:
            return await asyncio.wait_for(item.future, timeout=timeout)
        except asyncio.TimeoutError:
            raise QueueFullError(detail="Queue processing timed out")


# Singleton
_queue: Optional[RequestQueue] = None


def get_queue() -> RequestQueue:
    global _queue
    if _queue is None:
        _queue = RequestQueue()
    return _queue
