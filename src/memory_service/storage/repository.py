"""Repository functions for turns and memories.

Thin wrappers around SQLAlchemy queries. Kept as module-level functions
rather than a class because there's no shared state worth encapsulating —
session is passed explicitly so callers control transaction boundaries.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import bindparam, delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from memory_service.storage.models import Memory, Turn


# ---------- turns ----------


async def insert_turn(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str | None,
    timestamp: datetime,
    messages: list[dict],
    raw_text: str,
    embedding: list[float] | None,
    metadata: dict | None,
) -> Turn:
    turn = Turn(
        session_id=session_id,
        user_id=user_id,
        timestamp=timestamp,
        messages=messages,
        raw_text=raw_text,
        embedding=embedding,
        meta=metadata or {},
    )
    session.add(turn)
    await session.flush()
    return turn


async def search_turns_by_vector(
    session: AsyncSession,
    *,
    user_id: str | None,
    session_id: str | None,
    query_embedding: list[float],
    limit: int = 20,
) -> list[tuple[Turn, float]]:
    """Cosine similarity search over turn embeddings.

    Score is `1 - distance` so higher is better, matching the convention used
    elsewhere in the recall pipeline.
    """
    stmt = (
        select(Turn, Turn.embedding.cosine_distance(query_embedding).label("distance"))
        .where(Turn.embedding.is_not(None))
        .order_by(text("distance ASC"))
        .limit(limit)
    )
    if user_id is not None:
        stmt = stmt.where(Turn.user_id == user_id)
    if session_id is not None:
        stmt = stmt.where(Turn.session_id == session_id)
    rows = (await session.execute(stmt)).all()
    return [(row.Turn, 1.0 - float(row.distance)) for row in rows]


async def search_turns_by_fts(
    session: AsyncSession,
    *,
    user_id: str | None,
    session_id: str | None,
    query: str,
    limit: int = 20,
) -> list[tuple[Turn, float]]:
    """Lexical search using Postgres tsvector + ts_rank."""
    sql = text(
        """
        SELECT id, ts_rank(to_tsvector('english', raw_text),
                            plainto_tsquery('english', :q)) AS rank
        FROM turns
        WHERE to_tsvector('english', raw_text) @@ plainto_tsquery('english', :q)
          AND (:user_id IS NULL OR user_id = :user_id)
          AND (:session_id IS NULL OR session_id = :session_id)
        ORDER BY rank DESC
        LIMIT :limit
        """
    ).bindparams(
        bindparam("q"),
        bindparam("user_id"),
        bindparam("session_id"),
        bindparam("limit"),
    )
    rows = (
        await session.execute(
            sql,
            {"q": query, "user_id": user_id, "session_id": session_id, "limit": limit},
        )
    ).all()
    if not rows:
        return []
    ids = [row.id for row in rows]
    rank_by_id = {row.id: float(row.rank) for row in rows}
    turns = (await session.execute(select(Turn).where(Turn.id.in_(ids)))).scalars().all()
    return sorted(
        ((t, rank_by_id[t.id]) for t in turns), key=lambda pair: pair[1], reverse=True
    )


async def recent_turns_for_session(
    session: AsyncSession, *, session_id: str, limit: int = 5
) -> list[Turn]:
    stmt = (
        select(Turn)
        .where(Turn.session_id == session_id)
        .order_by(Turn.timestamp.desc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


# ---------- memories ----------


async def insert_memory(
    session: AsyncSession,
    *,
    user_id: str,
    type_: str,
    key: str,
    value: str,
    polarity: str,
    confidence: float,
    embedding: list[float] | None,
    source_session: str | None,
    source_turn: uuid.UUID | None,
    supersedes: uuid.UUID | None = None,
    active: bool = True,
    metadata: dict | None = None,
) -> Memory:
    memory = Memory(
        user_id=user_id,
        type=type_,
        key=key,
        value=value,
        polarity=polarity,
        confidence=confidence,
        embedding=embedding,
        source_session=source_session,
        source_turn=source_turn,
        supersedes=supersedes,
        active=active,
        meta=metadata or {},
    )
    session.add(memory)
    await session.flush()
    return memory


async def get_active_memories_by_key(
    session: AsyncSession, *, user_id: str, key: str
) -> list[Memory]:
    stmt = select(Memory).where(
        Memory.user_id == user_id, Memory.key == key, Memory.active.is_(True)
    )
    return list((await session.execute(stmt)).scalars().all())


async def supersede_memory(
    session: AsyncSession, *, old_id: uuid.UUID, new_id: uuid.UUID
) -> None:
    old = await session.get(Memory, old_id)
    if old is None:
        return
    old.active = False
    old.superseded_by = new_id


async def list_memories_for_user(
    session: AsyncSession, *, user_id: str, active_only: bool = False
) -> list[Memory]:
    stmt = select(Memory).where(Memory.user_id == user_id)
    if active_only:
        stmt = stmt.where(Memory.active.is_(True))
    stmt = stmt.order_by(Memory.created_at.desc())
    return list((await session.execute(stmt)).scalars().all())


async def search_memories_by_vector(
    session: AsyncSession,
    *,
    user_id: str,
    query_embedding: list[float],
    limit: int = 20,
    active_only: bool = True,
) -> list[tuple[Memory, float]]:
    stmt = (
        select(Memory, Memory.embedding.cosine_distance(query_embedding).label("distance"))
        .where(Memory.user_id == user_id, Memory.embedding.is_not(None))
        .order_by(text("distance ASC"))
        .limit(limit)
    )
    if active_only:
        stmt = stmt.where(Memory.active.is_(True))
    rows = (await session.execute(stmt)).all()
    return [(row.Memory, 1.0 - float(row.distance)) for row in rows]


async def search_memories_by_fts(
    session: AsyncSession,
    *,
    user_id: str,
    query: str,
    limit: int = 20,
    active_only: bool = True,
) -> list[tuple[Memory, float]]:
    sql = text(
        """
        SELECT id, ts_rank(to_tsvector('english', value),
                            plainto_tsquery('english', :q)) AS rank
        FROM memories
        WHERE to_tsvector('english', value) @@ plainto_tsquery('english', :q)
          AND user_id = :user_id
          AND (:active_only = false OR active = true)
        ORDER BY rank DESC
        LIMIT :limit
        """
    )
    rows = (
        await session.execute(
            sql,
            {"q": query, "user_id": user_id, "active_only": active_only, "limit": limit},
        )
    ).all()
    if not rows:
        return []
    ids = [row.id for row in rows]
    rank_by_id = {row.id: float(row.rank) for row in rows}
    memories = (
        (await session.execute(select(Memory).where(Memory.id.in_(ids)))).scalars().all()
    )
    return sorted(
        ((m, rank_by_id[m.id]) for m in memories), key=lambda pair: pair[1], reverse=True
    )


# ---------- admin ----------


async def delete_session(session: AsyncSession, *, session_id: str) -> None:
    """Delete all turns for a session and any memories sourced from those turns.

    The FK from memories.source_turn → turns.id has ON DELETE CASCADE so
    memory rows whose only provenance was this session disappear automatically.
    Memories whose source_turn is null (cross-session synthetic, future v6+)
    are left alone.
    """
    await session.execute(delete(Turn).where(Turn.session_id == session_id))


async def delete_user(session: AsyncSession, *, user_id: str) -> None:
    """Delete all turns and memories for a user.

    We delete memories explicitly first to avoid FK issues on the self-referential
    supersedes/superseded_by columns, then turns.
    """
    # Break self-references before delete.
    await session.execute(
        text("UPDATE memories SET supersedes = NULL, superseded_by = NULL WHERE user_id = :u"),
        {"u": user_id},
    )
    await session.execute(delete(Memory).where(Memory.user_id == user_id))
    await session.execute(delete(Turn).where(Turn.user_id == user_id))


async def get_supersession_chain(
    session: AsyncSession, *, memory_id: uuid.UUID
) -> list[Memory]:
    """Walk supersedes pointers backwards to build a history list.

    Returns oldest → newest. Used by /users/{user_id}/memories for inspection.
    """
    chain: list[Memory] = []
    seen: set[uuid.UUID] = set()
    current: Any = await session.get(Memory, memory_id)
    while current is not None and current.id not in seen:
        seen.add(current.id)
        chain.append(current)
        if current.supersedes is None:
            break
        current = await session.get(Memory, current.supersedes)
    return list(reversed(chain))
