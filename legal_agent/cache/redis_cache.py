"""Three-level Redis cache for the law_agent RAG pipeline.

Levels:
  L1 — Full query cache:  question → answer + sources + suggestions
  L2 — Sub-query cache:   query_variant → dense/sparse retrieval results
  L3 — Embedding cache:   query_text → embedding vector

All levels degrade gracefully to in-memory (L0) if Redis is unavailable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

import redis
from langchain_core.documents import Document

from legal_agent.config import settings

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def _hash(text: str) -> str:
    """Return MD5 hex digest of a normalized text string."""
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()


def _doc_to_dict(doc: Document) -> dict[str, Any]:
    """Serialize a LangChain Document to a JSON-safe dict."""
    return {"page_content": doc.page_content, "metadata": dict(doc.metadata)}


def _dict_to_doc(d: dict[str, Any]) -> Document:
    """Deserialize a dict back to a LangChain Document."""
    return Document(page_content=d["page_content"], metadata=d.get("metadata", {}))


def _docs_to_json(docs: list[Document]) -> str:
    """Serialize a list of Documents to JSON."""
    return json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False)


def _json_to_docs(data: str) -> list[Document]:
    """Deserialize JSON back to a list of Documents."""
    return [_dict_to_doc(item) for item in json.loads(data)]


def _sparse_to_json(results: list[tuple[Document, float]]) -> str:
    """Serialize sparse retrieval results to JSON."""
    return json.dumps(
        [{"doc": _doc_to_dict(d), "score": s} for d, s in results],
        ensure_ascii=False,
    )


def _json_to_sparse(data: str) -> list[tuple[Document, float]]:
    """Deserialize JSON back to sparse retrieval results."""
    return [
        (_dict_to_doc(item["doc"]), item["score"])
        for item in json.loads(data)
    ]


# ═══════════════════════════════════════════════════════════════
# Redis Cache
# ═══════════════════════════════════════════════════════════════

class RedisCache:
    """Three-level Redis cache for the RAG pipeline.

    All public methods return None on cache miss or Redis error,
    so callers can treat ``None`` uniformly as "not cached".
    """

    def __init__(self):
        self._client: redis.Redis | None = None
        self._available: bool | None = None  # tri-state: None=unchecked

    # ── connection management ──────────────────────────────

    @property
    def client(self) -> redis.Redis | None:
        """Lazy-connect to Redis. Returns None if unavailable.

        On first failure, marks unavailable permanently for the
        process lifetime — avoids repeated 2s timeouts stacking up
        across multiple cache levels.
        """
        if self._available is False:
            return None
        if self._client is None:
            try:
                self._client = redis.Redis(
                    host=settings.redis_host,
                    port=settings.redis_port,
                    db=settings.redis_db,
                    decode_responses=True,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                    protocol=2,  # RESP2 for Windows Redis 5.0 compatibility
                )
                self._client.ping()
                self._available = True
                logger.info("Redis connected: %s:%s db=%s",
                            settings.redis_host, settings.redis_port, settings.redis_db)
            except Exception:
                self._client = None
                # Auto-start local Redis if possible (Windows native install)
                if settings.redis_host in ("localhost", "127.0.0.1"):
                    if self._try_start_redis():
                        return self.client  # retry connection
                self._available = False
                logger.warning("Redis unavailable at %s:%s — caching disabled (all levels)",
                               settings.redis_host, settings.redis_port)
        return self._client

    @staticmethod
    def _try_start_redis() -> bool:
        """Attempt to start local Redis server if installed."""
        import subprocess
        import os
        redis_exe = settings.redis_server_path
        if not redis_exe or not os.path.exists(redis_exe):
            return False
        try:
            subprocess.Popen(
                [redis_exe, "--port", str(settings.redis_port),
                 "--maxmemory", "256mb", "--save", "", "--appendonly", "no"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=0x00000008,  # DETACHED_PROCESS
            )
            import time
            time.sleep(1.5)
            logger.info("Auto-started Redis at %s", redis_exe)
            return True
        except Exception:
            logger.debug("Failed to auto-start Redis", exc_info=True)
            return False

    @property
    def available(self) -> bool:
        """Is Redis currently reachable?"""
        return self.client is not None

    # ── L1: Full query cache ───────────────────────────────

    def get_full(self, query: str) -> dict[str, Any] | None:
        """Retrieve cached full-query result.

        Returns dict with keys ``answer``, ``sources``, ``suggestions``, ``ts``,
        or None on miss / error.
        """
        r = self.client
        if r is None:
            return None
        try:
            data = r.get(f"qa:full:{_hash(query)}")
            if data:
                return json.loads(data)
        except Exception:
            logger.debug("L1 get_full failed", exc_info=True)
        return None

    def set_full(
        self,
        query: str,
        answer: str,
        sources: list[dict],
        suggestions: list[str],
        ttl: int | None = None,
    ) -> bool:
        """Store full-query result in Redis."""
        r = self.client
        if r is None:
            return False
        try:
            key = f"qa:full:{_hash(query)}"
            value = json.dumps({
                "answer": answer,
                "sources": sources,
                "suggestions": suggestions,
                "ts": time.time(),
            }, ensure_ascii=False)
            r.setex(key, ttl or settings.cache_l1_ttl, value)
            return True
        except Exception:
            logger.debug("L1 set_full failed", exc_info=True)
            return False

    # ── L2: Sub-query variant cache ────────────────────────

    def get_subq_dense(self, query_text: str) -> list[Document] | None:
        """Retrieve cached dense (Chroma) results for a query variant."""
        r = self.client
        if r is None:
            return None
        try:
            data = r.get(f"qa:subq:{_hash(query_text)}:dense")
            if data:
                return _json_to_docs(data)
        except Exception:
            logger.debug("L2 get_subq_dense failed", exc_info=True)
        return None

    def set_subq_dense(
        self, query_text: str, docs: list[Document], ttl: int | None = None,
    ) -> bool:
        """Store dense retrieval results for a query variant."""
        r = self.client
        if r is None:
            return False
        try:
            r.setex(
                f"qa:subq:{_hash(query_text)}:dense",
                ttl or settings.cache_l2_ttl,
                _docs_to_json(docs),
            )
            return True
        except Exception:
            logger.debug("L2 set_subq_dense failed", exc_info=True)
            return False

    def get_subq_sparse(self, query_text: str) -> list[tuple[Document, float]] | None:
        """Retrieve cached sparse (BM25) results for a query variant."""
        r = self.client
        if r is None:
            return None
        try:
            data = r.get(f"qa:subq:{_hash(query_text)}:sparse")
            if data:
                return _json_to_sparse(data)
        except Exception:
            logger.debug("L2 get_subq_sparse failed", exc_info=True)
        return None

    def set_subq_sparse(
        self,
        query_text: str,
        results: list[tuple[Document, float]],
        ttl: int | None = None,
    ) -> bool:
        """Store sparse retrieval results for a query variant."""
        r = self.client
        if r is None:
            return False
        try:
            r.setex(
                f"qa:subq:{_hash(query_text)}:sparse",
                ttl or settings.cache_l2_ttl,
                _sparse_to_json(results),
            )
            return True
        except Exception:
            logger.debug("L2 set_subq_sparse failed", exc_info=True)
            return False

    # ── L3: Embedding cache ────────────────────────────────

    def get_embedding(self, query_text: str) -> list[float] | None:
        """Retrieve cached embedding vector."""
        r = self.client
        if r is None:
            return None
        try:
            data = r.get(f"qa:embed:{_hash(query_text)}")
            if data:
                return json.loads(data)
        except Exception:
            logger.debug("L3 get_embedding failed", exc_info=True)
        return None

    def set_embedding(
        self, query_text: str, embedding: list[float], ttl: int | None = None,
    ) -> bool:
        """Store embedding vector."""
        r = self.client
        if r is None:
            return False
        try:
            r.setex(
                f"qa:embed:{_hash(query_text)}",
                ttl or settings.cache_l3_ttl,
                json.dumps(embedding),
            )
            return True
        except Exception:
            logger.debug("L3 set_embedding failed", exc_info=True)
            return False

    # ── Management ─────────────────────────────────────────

    def reconnect(self) -> bool:
        """Force a reconnection attempt. Resets availability flag.

        Call this after starting/restarting Redis. Returns True on success.
        """
        self._available = None
        self._client = None
        return self.available

    def clear_all(self) -> int:
        """Delete all ``qa:*`` keys. Returns count of keys removed."""
        r = self.client
        if r is None:
            return 0
        try:
            keys = r.keys("qa:*")
            if keys:
                return r.delete(*keys)
        except Exception:
            logger.debug("clear_all failed", exc_info=True)
        return 0

    def invalidate_kb(self) -> int:
        """Clear caches invalidated by knowledge base changes.

        KB changes (new/updated/deleted laws) make L1 (full query)
        and L2 (sub-query) caches stale — the same question may now
        retrieve different documents.

        L3 (embedding) cache is NOT cleared — the embedding model
        hasn't changed, so query→vector mappings remain valid.

        Returns total number of keys cleared.
        """
        r = self.client
        if r is None:
            return 0
        cleared = 0
        try:
            # Clear L1: all full query caches
            l1_keys = r.keys("qa:full:*")
            if l1_keys:
                cleared += r.delete(*l1_keys)

            # Clear L2: all sub-query caches (dense + sparse)
            l2_keys = r.keys("qa:subq:*")
            if l2_keys:
                cleared += r.delete(*l2_keys)

            # L3 (qa:embed:*) intentionally preserved
            if cleared:
                logger.info("Cache invalidated (KB change): %d keys cleared", cleared)
        except Exception:
            logger.debug("invalidate_kb failed", exc_info=True)
        return cleared

    def invalidate_by_query(self, query: str) -> int:
        """Clear all cache entries related to a specific query.

        Useful when a user reports a bad answer and we want to
        force a fresh retrieval on next ask.

        Returns number of keys cleared.
        """
        r = self.client
        if r is None:
            return 0
        qhash = _hash(query)
        cleared = 0
        try:
            patterns = [
                f"qa:full:{qhash}",
                f"qa:subq:{qhash}:*",
                f"qa:embed:{qhash}",
            ]
            for pattern in patterns:
                keys = r.keys(pattern)
                if keys:
                    cleared += r.delete(*keys)
        except Exception:
            logger.debug("invalidate_by_query failed", exc_info=True)
        return cleared

    def stats(self) -> dict[str, Any]:
        """Return cache statistics for monitoring."""
        r = self.client
        if r is None:
            return {"available": False}

        try:
            info = r.info("keyspace")
            keys = r.keys("qa:*")
            by_level = {"L1": 0, "L2": 0, "L3": 0}
            for k in keys:
                kstr = k if isinstance(k, str) else k.decode()
                if ":full:" in kstr:
                    by_level["L1"] += 1
                elif ":subq:" in kstr:
                    by_level["L2"] += 1
                elif ":embed:" in kstr:
                    by_level["L3"] += 1
            return {
                "available": True,
                "total_keys": len(keys),
                "by_level": by_level,
                "keyspace": info,
            }
        except Exception:
            return {"available": False, "error": True}


# Singleton
cache = RedisCache()
