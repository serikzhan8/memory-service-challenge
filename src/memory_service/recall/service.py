"""Recall service — full v4+v5 pipeline.

Stage 1: query understanding (Claude Haiku) → QueryPlan with target_keys,
         entities, hyde_answer.
Stage 2: parallel multi-strategy retrieval — direct key lookup, embedding
         (query + HyDE blended), FTS, entity expansion. All user-scoped
         and active-only.
Stage 3: Reciprocal Rank Fusion across the four strategies.
Stage 4: Cross-encoder rerank (bge-reranker-base) of the top fused
         candidates against the original query.
Stage 5: Tiered context assembly under `max_tokens`:
           Tier 1  — pinned identity facts (capped)
           Tier 2  — reranked query-relevant memories
           Tier 3  — recent turn excerpts (only if Tier 2 is empty)

`/search` shares stages 1–4 and skips Stage 5 — returns the structured
list of reranked candidates.

Failure paths (none crash):
  - Anthropic down at Stage 1 → neutral plan, semantic + FTS only.
  - Reranker model fails to load → use fused score as the rerank score.
  - DB hits cosine threshold but reranker says "no" → still kept (we
    trust the floor more than the reranker for borderline cases).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from memory_service.config import settings
from memory_service.embed import embedder
from memory_service.observability import metrics
from memory_service.recall.fusion import reciprocal_rank_fusion
from memory_service.recall.query_understanding import QueryPlan, plan_query
from memory_service.recall.strategies import (
    direct_key_lookup,
    embedding_search,
    entity_expansion,
    fts_search,
)
from memory_service.recall.tokens import count_tokens
from memory_service.storage import repository as repo
from memory_service.storage.models import Memory, Turn

IDENTITY_KEY_PREFIXES = (
    "location.",
    "employment.",
    "dietary.",
    "relationship.",
    "pet.",
    "attribute.",
    "preference.communication_style",
)

# bge-reranker-base produces uncalibrated logits, not probabilities. In
# practice the model bottoms out around -10 for irrelevant pairs and
# reaches up to ~+1 for strong matches; relevant-but-not-top memories sit
# at -5 to -8. v3 used a single absolute floor (-9.0) that worked for the
# original fixture but is brittle: a query whose best match scores -8.9
# (just above floor) leaks all noise in; a query whose best scores +1
# keeps a -3 sibling that's actually unrelated.
#
# v7 splits the floor into two tests:
#
#   absolute   — "is the entire pile noise?". If even the top score is
#                below this, return nothing. Keeps the v3 noise-resistance
#                behaviour.
#   relative   — within the surviving pile, drop anything more than
#                `gap_from_top` below the top score. Self-calibrating
#                across content distributions; tighter on positive-scoring
#                queries (the +1.0 case), more permissive on within-topic
#                queries (the -7 cluster).
RELEVANCE_FLOOR_ABSOLUTE = -9.0
RELEVANCE_GAP_FROM_TOP = 4.0
RELEVANCE_FLOOR_TURN = 0.50

RERANK_TOP_N = 10                  # cap on candidates fed to /recall body


@dataclass(slots=True)
class RecallResult:
    context: str
    citations: list[dict]


# ---------- helpers ----------


def _is_identity_key(key: str) -> bool:
    return any(key.startswith(p) for p in IDENTITY_KEY_PREFIXES)


def _format_memory_line(m: Memory) -> str:
    """Render one memory as a Tier-2 bullet.

    Superseded memories (active=false, returned only when query.temporal
    is "previous" or "any") get a leading `(previously)` marker so the
    receiving agent can distinguish historical from current facts at a
    glance. Without this, the context line for a superseded "Stripe"
    looks identical to an active "Notion".
    """
    prefix = "(previously) " if not m.active else ""
    return f"- {prefix}{m.value} _(via {m.key})_"


def _format_turn_excerpt(turn: Turn, max_chars: int = 240) -> str:
    user_msgs = [m for m in (turn.messages or []) if m.get("role") == "user"]
    body = user_msgs[0]["content"] if user_msgs else turn.raw_text
    body = body.strip().replace("\n", " ")
    if len(body) > max_chars:
        body = body[: max_chars - 1].rstrip() + "…"
    return body


# ---------- pipeline stages ----------


async def _retrieve_candidates(
    session: AsyncSession,
    *,
    user_id: str,
    plan: QueryPlan,
    query: str,
    query_vec: list[float],
    hyde_vec: list[float] | None,
) -> list[tuple[Memory, float]]:
    """Stage 2 + 3: run all four strategies in parallel, fuse with RRF.

    The blended embedding for semantic search is mean(query_vec,
    hyde_vec) when HyDE is available, else the raw query embedding.
    """
    if hyde_vec:
        blended = [(a + b) / 2.0 for a, b in zip(query_vec, hyde_vec, strict=True)]
    else:
        blended = query_vec

    # AsyncSession can only be used by one coroutine at a time; we
    # serialise the strategies. The DB queries themselves are fast
    # (~5-15ms each on the fixture's data scale), so the wall-clock cost
    # of running them sequentially is negligible.
    direct_hits = await direct_key_lookup(
        session,
        user_id=user_id,
        target_keys=plan.target_keys,
        temporal=plan.temporal,
    )
    embed_hits = await embedding_search(
        session, user_id=user_id, query_vec=blended, limit=settings.recall_top_k
    )
    fts_hits = await fts_search(
        session, user_id=user_id, query=query, limit=settings.recall_top_k
    )
    entity_hits = await entity_expansion(
        session, user_id=user_id, entities=plan.entities, limit=settings.recall_top_k
    )

    fused = reciprocal_rank_fusion(
        direct_hits, embed_hits, fts_hits, entity_hits, k=settings.recall_rrf_k
    )
    return fused


async def _rerank_candidates(
    query: str, candidates: list[tuple[Memory, float]]
) -> list[tuple[Memory, float]]:
    """Stage 4: cross-encoder rerank of the top fused candidates against
    the *original* query (not the rewrite). Returns descending score.

    On reranker failure (model not loaded, score returns zeros) the
    fused order is preserved — no quality cliff.
    """
    if not candidates:
        return []

    top = candidates[: max(RERANK_TOP_N, 20)]
    passages = [f"{m.key}: {m.value}" for m, _ in top]
    scores = await embedder.rerank(query, passages)

    # If all scores are 0 (no reranker), fall back to the fused score.
    if not any(s != 0.0 for s in scores):
        return top

    paired = list(zip([m for m, _ in top], scores, strict=True))
    paired.sort(key=lambda pair: pair[1], reverse=True)

    if not paired:
        return []
    top_score = paired[0][1]
    # Absolute floor — noise pile.
    if top_score < RELEVANCE_FLOOR_ABSOLUTE:
        return []
    # Relative floor — within-query outliers. A `gap_from_top` of 4.0
    # means "keep results whose reranker score is no more than 4 logit
    # points worse than the best match for this query".
    return [
        (m, s) for m, s in paired if s >= top_score - RELEVANCE_GAP_FROM_TOP
    ]


async def _identity_tier(
    session: AsyncSession, *, user_id: str
) -> list[Memory]:
    rows = await repo.list_memories_for_user(
        session, user_id=user_id, active_only=True
    )
    return sorted(
        (m for m in rows if _is_identity_key(m.key)),
        key=lambda m: m.confidence,
        reverse=True,
    )


async def _turn_excerpts(
    session: AsyncSession,
    *,
    user_id: str | None,
    session_id: str | None,
    query_vec: list[float],
    limit: int = 5,
) -> list[tuple[Turn, float]]:
    hits = await repo.search_turns_by_vector(
        session,
        user_id=user_id,
        session_id=None if user_id else session_id,
        query_embedding=query_vec,
        limit=limit,
    )
    return [(t, s) for t, s in hits if s >= RELEVANCE_FLOOR_TURN]


# ---------- assembly ----------


def _assemble_context(
    *,
    identity: list[Memory],
    reranked: list[tuple[Memory, float]],
    turns: list[tuple[Turn, float]],
    max_tokens: int,
) -> tuple[str, list[dict]]:
    citations: list[dict] = []
    sections: list[str] = []
    used_tokens = 0
    overhead = 32
    seen_memory_ids: set = set()

    # Tier 1: identity (capped)
    if identity:
        cap = settings.identity_tier_token_cap
        body_lines: list[str] = []
        body_used = 0
        for m in identity:
            if m.id in seen_memory_ids:
                continue
            line = _format_memory_line(m)
            t = count_tokens(line) + 1
            if body_used + t > cap:
                break
            body_lines.append(line)
            body_used += t
            seen_memory_ids.add(m.id)
            citations.append(
                {
                    "turn_id": str(m.source_turn) if m.source_turn else "",
                    "score": round(m.confidence, 4),
                    "snippet": m.value,
                }
            )
        if body_lines:
            section = "## Known facts about this user\n" + "\n".join(body_lines) + "\n"
            section_tokens = count_tokens(section)
            if used_tokens + section_tokens + overhead <= max_tokens:
                sections.append(section)
                used_tokens += section_tokens

    # Tier 2: reranked query-relevant memories
    tier2_lines: list[str] = []
    for m, score in reranked:
        if m.id in seen_memory_ids:
            continue
        line = _format_memory_line(m)
        t = count_tokens(line) + 1
        if used_tokens + t + overhead > max_tokens:
            citations.append(
                {
                    "turn_id": str(m.source_turn) if m.source_turn else "",
                    "score": round(score, 4),
                    "snippet": m.value,
                }
            )
            continue
        tier2_lines.append(line)
        used_tokens += t
        seen_memory_ids.add(m.id)
        citations.append(
            {
                "turn_id": str(m.source_turn) if m.source_turn else "",
                "score": round(score, 4),
                "snippet": m.value,
            }
        )
    if tier2_lines:
        sections.append("## Relevant memories\n" + "\n".join(tier2_lines) + "\n")

    # Tier 3: turn excerpts — only when *no* memory-based context surfaced
    # at all. README: raw turns reintroduce retracted statements / superseded
    # facts when structured memories already cover the query. Tier 3 is for
    # cases where extraction simply missed something. The trigger condition
    # is "no Tier 1 AND no Tier 2 candidates retrieved" — not "Tier 2 body
    # is empty after dedup", which would mistakenly fall through whenever
    # Tier 2's only hit was already in Tier 1.
    have_memory_context = bool(identity) or bool(reranked)
    if not have_memory_context and turns and used_tokens + overhead < max_tokens:
        body_lines = []
        for turn, score in turns:
            snippet = _format_turn_excerpt(turn)
            ts = turn.timestamp.date().isoformat()
            line = f"- [{ts}] {snippet}"
            t = count_tokens(line) + 1
            if used_tokens + t + overhead > max_tokens:
                citations.append(
                    {
                        "turn_id": str(turn.id),
                        "score": round(score, 4),
                        "snippet": snippet,
                    }
                )
                continue
            body_lines.append(line)
            used_tokens += t
            citations.append(
                {
                    "turn_id": str(turn.id),
                    "score": round(score, 4),
                    "snippet": snippet,
                }
            )
        if body_lines:
            sections.append(
                "## Relevant from prior conversations\n" + "\n".join(body_lines) + "\n"
            )

    return "\n".join(sections), citations


# ---------- public API ----------


async def recall(
    session: AsyncSession,
    *,
    query: str,
    user_id: str | None,
    session_id: str,
    max_tokens: int,
) -> RecallResult:
    if not query.strip():
        return RecallResult(context="", citations=[])

    metrics.incr("recall.requests.total")

    # Stage 1 + query embedding (parallel: query understanding and
    # embedding don't depend on each other).
    t0 = time.perf_counter()
    plan_task = plan_query(query)
    query_vec_task = embedder.embed_one(query)
    plan, query_vec = await asyncio.gather(plan_task, query_vec_task)
    metrics.observe("recall.stage.query_understanding.latency_ms",
                    (time.perf_counter() - t0) * 1000)

    hyde_vec: list[float] | None = None
    if plan.hyde_answer:
        hyde_vec = await embedder.embed_one(plan.hyde_answer)

    identity: list[Memory] = []
    fused: list[tuple[Memory, float]] = []
    if user_id:
        t1 = time.perf_counter()
        identity = await _identity_tier(session, user_id=user_id)
        fused = await _retrieve_candidates(
            session,
            user_id=user_id,
            plan=plan,
            query=query,
            query_vec=query_vec,
            hyde_vec=hyde_vec,
        )
        metrics.observe("recall.stage.retrieval.latency_ms",
                        (time.perf_counter() - t1) * 1000)

    t2 = time.perf_counter()
    reranked = await _rerank_candidates(query, fused)
    metrics.observe("recall.stage.rerank.latency_ms",
                    (time.perf_counter() - t2) * 1000)
    if reranked:
        # Track the top rerank score so we can see how the floor behaves
        # in practice. Useful for tuning when content drifts.
        metrics.observe("recall.rerank_top_score", reranked[0][1])

    turn_excerpts = await _turn_excerpts(
        session, user_id=user_id, session_id=session_id, query_vec=query_vec, limit=5
    )

    if not identity and not reranked and not turn_excerpts:
        metrics.incr("recall.empty_results.total")
        return RecallResult(context="", citations=[])

    context, citations = _assemble_context(
        identity=identity,
        reranked=reranked[:RERANK_TOP_N],
        turns=turn_excerpts,
        max_tokens=max_tokens,
    )
    return RecallResult(context=context, citations=citations)


async def search(
    session: AsyncSession,
    *,
    query: str,
    user_id: str | None,
    session_id: str | None,
    limit: int,
) -> list[dict]:
    """Structured search: full retrieval through reranking, no prose
    assembly, no token budget. Memory-first; falls back to turns when the
    user has none or the query targets none of them."""
    if not query.strip():
        return []

    plan_task = plan_query(query)
    query_vec_task = embedder.embed_one(query)
    plan, query_vec = await asyncio.gather(plan_task, query_vec_task)
    hyde_vec = await embedder.embed_one(plan.hyde_answer) if plan.hyde_answer else None

    out: list[dict] = []
    if user_id:
        fused = await _retrieve_candidates(
            session,
            user_id=user_id,
            plan=plan,
            query=query,
            query_vec=query_vec,
            hyde_vec=hyde_vec,
        )
        reranked = await _rerank_candidates(query, fused)
        for m, score in reranked[:limit]:
            out.append(
                {
                    "content": m.value,
                    "score": round(float(score), 4),
                    "session_id": m.source_session,
                    "timestamp": m.created_at,
                    "metadata": {"key": m.key, "type": m.type, **(m.meta or {})},
                }
            )

    if len(out) < limit:
        for turn, score in await repo.search_turns_by_vector(
            session,
            user_id=user_id,
            session_id=session_id,
            query_embedding=query_vec,
            limit=limit,
        ):
            if score < RELEVANCE_FLOOR_TURN:
                continue
            out.append(
                {
                    "content": _format_turn_excerpt(turn, max_chars=400),
                    "score": round(score, 4),
                    "session_id": turn.session_id,
                    "timestamp": turn.timestamp,
                    "metadata": turn.meta or {},
                }
            )
            if len(out) >= limit:
                break

    return out[:limit]
