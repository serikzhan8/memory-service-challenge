"""Retrieval strategies for the v4 hybrid pipeline.

Each strategy returns `list[(Memory, float)]` — a ranked list of memories
with a strategy-local score. The fusion step combines them via
Reciprocal Rank Fusion, so absolute score scales don't matter; only
ranks do.

Strategies:
  - direct_key_lookup:  pull active memories matching `target_keys` from
                        the query plan. Highest precision when applicable.
  - embedding_search:   cosine over `memories.embedding` using the query +
                        HyDE answer as a blended embedding.
  - fts_search:         tsvector + ts_rank lexical search.
  - entity_expansion:   for each entity in the plan, find memories whose
                        value contains the entity string, then return
                        them. Cheap pivot retrieval.

All four are user-scoped and active-only. Anonymous users (no user_id)
get an empty result for memory-targeted strategies — there's nothing
durable to recall.
"""

from __future__ import annotations

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from memory_service.recall.query_understanding import QueryPlan
from memory_service.storage import repository as repo
from memory_service.storage.models import Memory


async def direct_key_lookup(
    session: AsyncSession,
    *,
    user_id: str,
    target_keys: list[str],
    temporal: str = "current",
) -> list[tuple[Memory, float]]:
    """Look up memories by key.

    `temporal` controls whether we include superseded (active=false) rows:
      - "current"  : active only.
      - "previous" : active=false only — the user is asking about history.
      - "any"      : both, with active rows ranked above superseded.
    """
    if not user_id or not target_keys:
        return []

    stmt = select(Memory).where(
        Memory.user_id == user_id, Memory.key.in_(target_keys)
    )
    if temporal == "current":
        stmt = stmt.where(Memory.active.is_(True))
    elif temporal == "previous":
        stmt = stmt.where(Memory.active.is_(False))
    # "any" → no filter on active

    rows = list((await session.execute(stmt)).scalars().all())
    # Score: active rows get full confidence, superseded get a small
    # penalty so they rank below current facts in fusion. The penalty is
    # mild — RRF ultimately sorts by rank, not score scale.
    def _score(m: Memory) -> float:
        return m.confidence * (1.0 if m.active else 0.7)

    rows.sort(key=_score, reverse=True)
    return [(m, _score(m)) for m in rows]


async def embedding_search(
    session: AsyncSession,
    *,
    user_id: str,
    query_vec: list[float],
    limit: int = 20,
) -> list[tuple[Memory, float]]:
    if not user_id:
        return []
    return await repo.search_memories_by_vector(
        session, user_id=user_id, query_embedding=query_vec, limit=limit, active_only=True
    )


async def fts_search(
    session: AsyncSession, *, user_id: str, query: str, limit: int = 20
) -> list[tuple[Memory, float]]:
    if not user_id or not query.strip():
        return []
    return await repo.search_memories_by_fts(
        session, user_id=user_id, query=query, limit=limit, active_only=True
    )


async def entity_expansion(
    session: AsyncSession,
    *,
    user_id: str,
    entities: list[str],
    limit: int = 20,
) -> list[tuple[Memory, float]]:
    """For each entity, find memories whose value contains it (case-insensitive).

    Then return those memories *plus* a small expansion: other active
    memories on the same user. The expansion is what makes this useful
    for multi-hop questions like "what city does the user with dog
    Biscuit live in" — finding the Biscuit memory pulls in the user's
    other memories, including location.

    Within-pipeline scoring: 1.0 for exact entity matches, 0.5 for
    expansion hits. RRF re-ranks across strategies so this scale is
    informational.
    """
    if not user_id or not entities:
        return []

    # 1. Direct entity matches.
    direct: list[Memory] = []
    for ent in entities:
        sql = text(
            """
            SELECT id FROM memories
            WHERE user_id = :u AND active = true AND value ILIKE :pat
            ORDER BY confidence DESC
            LIMIT :lim
            """
        )
        rows = (
            await session.execute(
                sql, {"u": user_id, "pat": f"%{ent}%", "lim": limit}
            )
        ).all()
        if not rows:
            continue
        ids = [r.id for r in rows]
        direct.extend(
            (await session.execute(select(Memory).where(Memory.id.in_(ids))))
            .scalars()
            .all()
        )
    if not direct:
        return []

    # 2. Expand to other active memories for this user, but skip the ones
    # already in `direct` to avoid double-listing.
    direct_ids = {m.id for m in direct}
    other_stmt = (
        select(Memory)
        .where(
            Memory.user_id == user_id,
            Memory.active.is_(True),
            Memory.id.notin_(direct_ids),
        )
        .limit(limit)
    )
    other = list((await session.execute(other_stmt)).scalars().all())

    # Score: direct gets 1.0, expansion gets 0.5.
    scored: list[tuple[Memory, float]] = [(m, 1.0) for m in direct]
    scored.extend((m, 0.5) for m in other)
    return scored
