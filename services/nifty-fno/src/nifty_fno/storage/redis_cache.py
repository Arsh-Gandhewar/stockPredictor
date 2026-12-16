"""Redis caching & PubSub fan-out client with deterministic in-memory fallback."""

import asyncio
import json
import time
from typing import Any, Optional
import redis


class RedisCacheClient:
    """Caches hot snapshots/signals in Redis, falling back gracefully to in-memory TTL store."""

    def __init__(self, redis_url: Optional[str] = None) -> None:
        self.redis_url = redis_url
        self._client: Optional[redis.Redis] = None
        self._redis_available = False
        self._mem_cache: dict[str, tuple[float, str]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[str]]] = {}

        if redis_url:
            try:
                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=0.5)
                if client.ping():
                    self._client = client
                    self._redis_available = True
            except Exception:
                self._client = None
                self._redis_available = False

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis_available else "memory_fallback"

    def set_json(self, key: str, payload: Any, ttl_seconds: int = 30) -> None:
        raw = json.dumps(payload, default=str)
        if self._client is not None:
            try:
                self._client.setex(key, ttl_seconds, raw)
                return
            except Exception:
                pass
        self._mem_cache[key] = (time.monotonic() + ttl_seconds, raw)

    def get_json(self, key: str) -> Optional[Any]:
        if self._client is not None:
            try:
                raw = self._client.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        entry = self._mem_cache.get(key)
        if not entry:
            return None
        expires_at, raw = entry
        if time.monotonic() > expires_at:
            self._mem_cache.pop(key, None)
            return None
        return json.loads(raw)

    async def publish_channel(self, channel: str, payload: Any) -> int:
        raw = json.dumps(payload, default=str)
        delivered = 0
        if self._client is not None:
            try:
                delivered = int(self._client.publish(channel, raw))
            except Exception:
                pass
        for q in list(self._subscribers.get(channel, [])):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await q.put(raw)
            delivered += 1
        return delivered

    def subscribe_local(self, channel: str, maxsize: int = 64) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.setdefault(channel, []).append(q)
        return q

    def unsubscribe_local(self, channel: str, q: asyncio.Queue[str]) -> None:
        subs = self._subscribers.get(channel)
        if subs and q in subs:
            subs.remove(q)
