"""
Prometheus-style metrics middleware.

Exposes /metrics with request counts, latencies, error rates, etc.
Uses a lightweight in-memory implementation (no prometheus_client dep).
"""
from __future__ import annotations

import time
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response


class MetricsCollector:
    """Simple in-memory metrics collector."""

    def __init__(self) -> None:
        self._request_count: dict[str, int] = defaultdict(int)
        self._error_count: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, list[float]] = defaultdict(list)
        self._status_counts: dict[int, int] = defaultdict(int)
        self._start_time = time.time()

    def record_request(
        self,
        method: str,
        path: str,
        status: int,
        latency_ms: float,
    ) -> None:
        key = f"{method}:{path}"
        self._request_count[key] += 1
        self._status_counts[status] += 1
        self._latencies[key].append(latency_ms)

        if status >= 400:
            self._error_count[key] += 1

    def record_by_tier(self, tier: str) -> None:
        self._request_count[f"tier:{tier}"] += 1

    @property
    def total_requests(self) -> int:
        return sum(self._request_count.values())

    @property
    def total_errors(self) -> int:
        return sum(self._error_count.values())

    @property
    def avg_latency(self) -> float:
        all_latencies = []
        for lats in self._latencies.values():
            all_latencies.extend(lats[-100:])  # last 100 per endpoint
        return sum(all_latencies) / len(all_latencies) if all_latencies else 0

    @property
    def uptime(self) -> float:
        return time.time() - self._start_time

    def to_prometheus(self) -> str:
        lines: list[str] = []

        lines.append("# HELP gemma_requests_total Total requests per endpoint")
        lines.append("# TYPE gemma_requests_total counter")
        for key, count in sorted(self._request_count.items()):
            method, path = key.split(":", 1) if ":" in key else ("", key)
            if method.startswith("tier"):
                lines.append(f'gemma_requests_by_tier{{tier="{path}"}} {count}')
            else:
                labels = f'method="{method}",path="{path}"'
                lines.append(f"gemma_requests_total{{{labels}}} {count}")

        lines.append("")
        lines.append("# HELP gemma_errors_total Total errors per endpoint")
        lines.append("# TYPE gemma_errors_total counter")
        for key, count in sorted(self._error_count.items()):
            method, path = key.split(":", 1)
            labels = f'method="{method}",path="{path}"'
            lines.append(f"gemma_errors_total{{{labels}}} {count}")

        lines.append("")
        lines.append("# HELP gemma_latency_ms Average latency per endpoint")
        lines.append("# TYPE gemma_latency_ms gauge")
        for key, lats in sorted(self._latencies.items()):
            method, path = key.split(":", 1)
            avg = sum(lats) / len(lats) if lats else 0
            labels = f'method="{method}",path="{path}"'
            lines.append(f"gemma_latency_ms{{{labels}}} {round(avg, 2)}")

        lines.append("")
        lines.append(f"gemma_uptime_seconds {round(self.uptime, 1)}")
        lines.append(f"gemma_status_codes_total{{code=\"200\"}} {self._status_counts.get(200, 0)}")
        lines.append(f"gemma_status_codes_total{{code=\"400\"}} {self._status_counts.get(400, 0)}")
        lines.append(f"gemma_status_codes_total{{code=\"401\"}} {self._status_counts.get(401, 0)}")
        lines.append(f"gemma_status_codes_total{{code=\"429\"}} {self._status_counts.get(429, 0)}")
        lines.append(f"gemma_status_codes_total{{code=\"500\"}} {self._status_counts.get(500, 0)}")
        lines.append(f"gemma_status_codes_total{{code=\"502\"}} {self._status_counts.get(502, 0)}")

        return "\n".join(lines) + "\n"


# Global collector
collector = MetricsCollector()


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        start = time.time()
        response = await call_next(request)
        latency = (time.time() - start) * 1000

        # Skip metrics endpoint itself
        if request.url.path != "/metrics":
            collector.record_request(
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                latency_ms=latency,
            )

        return response
