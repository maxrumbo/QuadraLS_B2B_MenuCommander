"""Cache, rate-limiter, and job-queue backend supporting Redis with in-memory fallback."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

TRAIN_QUEUE_KEY = "pos_recommender:train_jobs"


class InMemoryCacheBackend:
    """Thread-safe in-memory TTL cache, rate limiter, and FIFO queue for local/test runs."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: Dict[str, tuple[float, str]] = {}
        self._rate_windows: Dict[str, Deque[float]] = {}
        self._queue: Deque[str] = deque()

    def get_json(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, raw = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 60) -> None:
        expires_at = time.monotonic() + max(ttl_seconds, 1)
        payload = json.dumps(value)
        with self._lock:
            self._store[key] = (expires_at, payload)

    def delete_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    def allow_rate_limit(self, tenant_id: str, limit_per_min: int) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            window = self._rate_windows.setdefault(tenant_id, deque())
            while window and window[0] < cutoff:
                window.popleft()
            if len(window) >= limit_per_min:
                return False
            window.append(now)
            return True

    def enqueue_train_job(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self._queue.append(json.dumps(payload))

    def pop_train_job(self, timeout_seconds: int = 1) -> Optional[Dict[str, Any]]:
        del timeout_seconds
        with self._lock:
            if not self._queue:
                return None
            return json.loads(self._queue.popleft())


class RedisCacheBackend:
    """Redis-backed cache, sliding-window rate limiter, and async training job queue."""

    backend_name = "redis"

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def get_json(self, key: str) -> Optional[Any]:
        raw = self._client.get(key)
        return json.loads(raw) if raw is not None else None

    def set_json(self, key: str, value: Any, ttl_seconds: int = 60) -> None:
        self._client.setex(key, max(ttl_seconds, 1), json.dumps(value))

    def delete_prefix(self, prefix: str) -> int:
        deleted = 0
        for key in self._client.scan_iter(match=f"{prefix}*"):
            deleted += int(self._client.delete(key))
        return deleted

    def allow_rate_limit(self, tenant_id: str, limit_per_min: int) -> bool:
        bucket = int(time.time() // 60)
        key = f"ratelimit:{tenant_id}:{bucket}"
        count = int(self._client.incr(key))
        if count == 1:
            self._client.expire(key, 65)
        return count <= limit_per_min

    def enqueue_train_job(self, payload: Dict[str, Any]) -> None:
        self._client.rpush(TRAIN_QUEUE_KEY, json.dumps(payload))

    def pop_train_job(self, timeout_seconds: int = 5) -> Optional[Dict[str, Any]]:
        result = self._client.blpop(TRAIN_QUEUE_KEY, timeout=timeout_seconds)
        if not result:
            return None
        _, raw = result
        return json.loads(raw)


def build_cache_backend(redis_url: Optional[str]) -> InMemoryCacheBackend | RedisCacheBackend:
    """Instantiate Redis backend if REDIS_URL is provided, else in-memory fallback."""
    if redis_url:
        return RedisCacheBackend(redis_url)
    return InMemoryCacheBackend()
