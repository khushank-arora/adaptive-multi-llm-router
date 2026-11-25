"""Redis Semantic Cache Service — Phase 3.

Provides exact-match and near-duplicate caching of LLM evaluation results using Redis.
Gracefully falls back to an in-process LRU dict when Redis is unavailable so the app
runs without Redis installed/running.

Cache key strategy:
  - Exact cache key: SHA-256 hash of lowercased, whitespace-normalised prompt.
  - TTL: 1 hour by default (configurable via REDIS_CACHE_TTL_SECONDS).
  - Cache value: full JSON blob of the evaluation_done SSE payload (candidates + winner).

On cache hit the controller emits {"event": "cache_hit", ...} and returns immediately,
saving all LLM API latency and cost.
"""

import json
import hashlib
import logging
import asyncio
from typing import Optional, Any, Dict
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory LRU fallback (used when Redis is unavailable)
# ---------------------------------------------------------------------------
_IN_MEMORY_CACHE: Dict[str, Any] = {}
_IN_MEMORY_MAX_SIZE = 256  # max entries
_redis_available = False
_redis_client = None
_redis_init_lock = asyncio.Lock()


async def _get_redis_client():
    """Lazily initialise Redis client. Returns None if Redis is unavailable."""
    global _redis_client, _redis_available
    async with _redis_init_lock:
        if _redis_client is not None:
            return _redis_client if _redis_available else None
        try:
            import redis.asyncio as aioredis
            from app.core.config import get_settings
            settings = get_settings()
            client = aioredis.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            # Ping to verify connection
            await client.ping()
            _redis_client = client
            _redis_available = True
            logger.info(f"Redis cache connected: {settings.REDIS_URL}")
        except Exception as e:
            _redis_available = False
            _redis_client = None
            logger.warning(f"Redis unavailable ({e}). Using in-memory LRU fallback cache.")
    return _redis_client if _redis_available else None


def _make_cache_key(prompt: str) -> str:
    """Deterministic SHA-256 key from normalised prompt text."""
    normalised = " ".join(prompt.lower().split())
    return "llm_eval:" + hashlib.sha256(normalised.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class CacheService:
    """Thin async wrapper around Redis (or in-memory fallback) for eval result caching."""

    @staticmethod
    async def get(prompt: str) -> Optional[Dict[str, Any]]:
        """Return cached evaluation payload for prompt, or None on miss."""
        key = _make_cache_key(prompt)
        redis = await _get_redis_client()

        if redis is not None:
            try:
                raw = await redis.get(key)
                if raw:
                    logger.info(f"Cache HIT (Redis) for prompt hash {key[-8:]}")
                    return json.loads(raw)
            except Exception as e:
                logger.warning(f"Redis GET error ({e}); falling back to in-memory")

        # In-memory fallback
        entry = _IN_MEMORY_CACHE.get(key)
        if entry:
            logger.info(f"Cache HIT (in-memory) for prompt hash {key[-8:]}")
            return entry
        return None

    @staticmethod
    async def set(prompt: str, payload: Dict[str, Any], ttl_seconds: int = 3600) -> None:
        """Store evaluation payload with TTL. Fire-and-forget; never raises."""
        key = _make_cache_key(prompt)
        redis = await _get_redis_client()

        if redis is not None:
            try:
                await redis.setex(key, ttl_seconds, json.dumps(payload, default=str))
                logger.info(f"Cache SET (Redis) key {key[-8:]}, TTL={ttl_seconds}s")
                return
            except Exception as e:
                logger.warning(f"Redis SET error ({e}); writing to in-memory fallback")

        # In-memory fallback — evict oldest entry if full
        if len(_IN_MEMORY_CACHE) >= _IN_MEMORY_MAX_SIZE:
            oldest = next(iter(_IN_MEMORY_CACHE))
            del _IN_MEMORY_CACHE[oldest]
        _IN_MEMORY_CACHE[key] = payload
        logger.info(f"Cache SET (in-memory) key {key[-8:]}")

    @staticmethod
    async def invalidate(prompt: str) -> None:
        """Explicitly remove a cached entry."""
        key = _make_cache_key(prompt)
        redis = await _get_redis_client()
        if redis is not None:
            try:
                await redis.delete(key)
            except Exception:
                pass
        _IN_MEMORY_CACHE.pop(key, None)

    @staticmethod
    async def clear_all() -> int:
        """Clear entire cache. Returns number of keys removed (best-effort)."""
        redis = await _get_redis_client()
        removed = 0
        if redis is not None:
            try:
                keys = await redis.keys("llm_eval:*")
                if keys:
                    removed = await redis.delete(*keys)
            except Exception:
                pass
        in_mem_count = len(_IN_MEMORY_CACHE)
        _IN_MEMORY_CACHE.clear()
        return removed + in_mem_count

    @staticmethod
    async def stats() -> Dict[str, Any]:
        """Return cache backend info for health endpoint."""
        redis = await _get_redis_client()
        if redis is not None:
            try:
                info = await redis.info("server")
                keys = await redis.keys("llm_eval:*")
                return {
                    "backend": "redis",
                    "available": True,
                    "entries": len(keys),
                    "redis_version": info.get("redis_version", "unknown"),
                }
            except Exception as e:
                return {"backend": "redis", "available": False, "error": str(e)}
        return {
            "backend": "in_memory",
            "available": True,
            "entries": len(_IN_MEMORY_CACHE),
            "max_size": _IN_MEMORY_MAX_SIZE,
        }
