"""Structured JSON request logging middleware and lightweight metrics collector."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("pos_recommender.api")


class MetricsRegistry:
    """Thread-safe in-process metrics for /metrics observability endpoint."""

    def __init__(self, max_samples: int = 1000) -> None:
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.error_requests: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._latencies_ms: Deque[float] = deque(maxlen=max_samples)

    def record_request(self, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            if status_code >= 400:
                self.error_requests += 1
            self._latencies_ms.append(latency_ms)

    def record_cache(self, hit: bool) -> None:
        with self._lock:
            if hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1

    def snapshot(self, loaded_tenants: int) -> Dict[str, Any]:
        with self._lock:
            samples = sorted(self._latencies_ms)
            p50 = samples[len(samples) // 2] if samples else 0.0
            p95 = samples[min(len(samples) - 1, int(len(samples) * 0.95))] if samples else 0.0
            total_cache = self.cache_hits + self.cache_misses
            hit_ratio = (self.cache_hits / total_cache) if total_cache else 0.0
            return {
                "total_requests": self.total_requests,
                "error_requests": self.error_requests,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "cache_hit_ratio": round(hit_ratio, 4),
                "latency_p50_ms": round(p50, 2),
                "latency_p95_ms": round(p95, 2),
                "loaded_tenants": loaded_tenants,
            }


class StructuredLoggingMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID and emit structured JSON logs + latency metrics per request."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - start) * 1000.0

        tenant_id = getattr(request.state, "tenant_id", None)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"

        metrics: MetricsRegistry = request.app.state.metrics
        metrics.record_request(response.status_code, latency_ms)

        log_entry = {
            "request_id": request_id,
            "tenant_id": tenant_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": round(latency_ms, 2),
        }
        logger.info(json.dumps(log_entry))
        return response
