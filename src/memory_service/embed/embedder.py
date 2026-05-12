"""Embedder + reranker singletons.

Loaded at app startup so the first request after `docker compose up` doesn't
pay the model-init cost. Embedding runs in a thread pool because fastembed
is sync — we don't want to block the event loop on the ~30-50ms CPU work.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import TYPE_CHECKING

import structlog

from memory_service.config import settings

if TYPE_CHECKING:
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

log = structlog.get_logger()


@lru_cache(maxsize=1)
def _embedder() -> "TextEmbedding":
    from fastembed import TextEmbedding

    log.info("loading_embedder", model=settings.embed_model)
    return TextEmbedding(model_name=settings.embed_model)


@lru_cache(maxsize=1)
def _reranker() -> "TextCrossEncoder | None":
    """Lazy-loaded; returns None if the model isn't installable.

    v1 doesn't use this (naive top-k). Kept here so v5 can flip a switch
    without re-architecting.
    """
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError:
        log.warning("reranker_unavailable", reason="fastembed has no cross-encoder support")
        return None
    try:
        log.info("loading_reranker", model=settings.rerank_model)
        return TextCrossEncoder(model_name=settings.rerank_model)
    except Exception as e:
        log.warning("reranker_load_failed", error=str(e))
        return None


async def embed_one(text: str) -> list[float]:
    if not text.strip():
        return [0.0] * settings.embed_dim
    return (await embed_many([text]))[0]


async def embed_many(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    def _run() -> list[list[float]]:
        # fastembed.embed returns a generator of np.ndarray
        return [vec.tolist() for vec in _embedder().embed(texts)]

    return await asyncio.to_thread(_run)


async def rerank(query: str, passages: list[str]) -> list[float]:
    """Return a relevance score per passage. Higher = more relevant.

    Falls back to zeros if the reranker is unavailable, so callers can blend
    its output with other ranking signals without special-casing the
    no-reranker path.
    """
    if not passages:
        return []
    rr = _reranker()
    if rr is None:
        return [0.0] * len(passages)

    def _run() -> list[float]:
        return [float(s) for s in rr.rerank(query, passages)]

    return await asyncio.to_thread(_run)


_warmed = False


def warm_up() -> None:
    """Force model loading; call from app startup hook.

    The embedder is always warmed (it's used on the /turns path and we
    don't want the first request slow). The reranker is gated by
    `settings.prewarm_reranker` (default True in production, False in
    tests): pre-warming saves ~60s on the first /recall but pushes the
    container's resident set up by ~280MB, which combined with the test
    suite's per-test lifespan pattern pushed a 7.6GB Docker host into OOM.
    """
    from memory_service.config import settings

    global _warmed
    _embedder()
    if settings.prewarm_reranker:
        _reranker()
    _warmed = True


def is_ready() -> bool:
    """True iff `warm_up` has run successfully."""
    return _warmed
