"""Ingest service for POST /turns.

v3: turn persistence + Pass-1 extraction + Pass-2 reconciliation, all in
one Postgres transaction. After 201 returns:
  - the turn row is committed
  - extracted candidates have either replaced existing same-key memories
    (supersede / refine), been added alongside (coexist), or been
    dropped (reject) — atomically
  - the supersession chain is queryable via /users/{user_id}/memories

Sequence per candidate:
  1. embed candidate value (batch with siblings — done in _persist)
  2. look up existing active memories with same (user_id, key)
  3. if any exist, call reconciler for a verdict
  4. apply verdict in the open transaction

If the reconciler call fails, we fall back to a conservative supersede
(see reconciler._fallback). The turn is always persisted regardless of
extraction or reconciliation failure — degraded mode > unavailability.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from memory_service.embed import embedder
from memory_service.extraction.extractor import MemoryCandidate, extract_candidates
from memory_service.extraction.reconciler import ReconcileResult, reconcile_batch
from memory_service.observability import metrics
from memory_service.storage import repository as repo
from memory_service.storage.models import Memory

log = structlog.get_logger()


def _flatten_messages(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        role = (m.get("role") or "").strip().upper() or "UNKNOWN"
        name = (m.get("name") or "").strip()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = f"{role}({name})" if name else role
        parts.append(f"{prefix}: {content}")
    return "\n".join(parts)


def _format_memory_value(c: MemoryCandidate) -> str:
    if c.polarity == "negative":
        return f"NOT {c.value}"
    if c.polarity == "uncertain":
        return f"MAYBE {c.value}"
    return c.value


async def _insert_no_conflict(
    session: AsyncSession,
    *,
    candidate: MemoryCandidate,
    embedding: list[float] | None,
    user_id: str,
    source_session: str,
    source_turn: uuid.UUID,
) -> Memory:
    return await repo.insert_memory(
        session,
        user_id=user_id,
        type_=candidate.type,
        key=candidate.key,
        value=_format_memory_value(candidate),
        polarity=candidate.polarity,
        confidence=candidate.confidence,
        embedding=embedding,
        source_session=source_session,
        source_turn=source_turn,
        metadata={
            "evidence_span": candidate.evidence_span,
            "implicit": candidate.implicit,
        },
    )


async def _apply_verdict(
    session: AsyncSession,
    *,
    candidate: MemoryCandidate,
    embedding: list[float] | None,
    existing_list: list[Memory],
    verdict_result: ReconcileResult,
    user_id: str,
    source_session: str,
    source_turn: uuid.UUID,
) -> Memory | None:
    """Apply a reconciliation verdict atomically. The existing-list lookup
    happened earlier (during bucketing); we re-use it here so we don't
    double-query the DB."""
    value = _format_memory_value(candidate)
    metadata = {
        "evidence_span": candidate.evidence_span,
        "implicit": candidate.implicit,
        "reconcile_reason": verdict_result.reason,
    }
    log.info(
        "reconciled",
        key=candidate.key,
        verdict=verdict_result.verdict,
        reason=verdict_result.reason,
    )
    metrics.incr(f"reconcile.verdict.{verdict_result.verdict}.total")

    if verdict_result.verdict == "reject":
        return None

    if verdict_result.verdict == "coexist":
        return await repo.insert_memory(
            session,
            user_id=user_id,
            type_=candidate.type,
            key=candidate.key,
            value=value,
            polarity=candidate.polarity,
            confidence=candidate.confidence,
            embedding=embedding,
            source_session=source_session,
            source_turn=source_turn,
            metadata=metadata,
        )

    # supersede / refine
    if verdict_result.verdict == "refine" and verdict_result.merged_value:
        value = verdict_result.merged_value
        metadata["refined_from"] = existing_list[0].value

    # Pick the most recent existing memory as the supersedes target.
    existing_latest = max(existing_list, key=lambda m: m.created_at)
    new_mem = await repo.insert_memory(
        session,
        user_id=user_id,
        type_=candidate.type,
        key=candidate.key,
        value=value,
        polarity=candidate.polarity,
        confidence=candidate.confidence,
        embedding=embedding,
        source_session=source_session,
        source_turn=source_turn,
        supersedes=existing_latest.id,
        metadata=metadata,
    )
    # Mark all prior actives for this key as superseded by the new one
    # (handles the rare case where coexist left multiple actives).
    for old in existing_list:
        await repo.supersede_memory(session, old_id=old.id, new_id=new_mem.id)
    return new_mem


async def _persist_candidates(
    session: AsyncSession,
    *,
    candidates: list[MemoryCandidate],
    user_id: str,
    source_session: str,
    source_turn: uuid.UUID,
) -> int:
    """Two-pass insert.

    1. Embed everything in one fastembed batch.
    2. For each candidate, look up active same-key memories. Bucket into
       no-conflict (insert directly) and with-conflict (gather pairs).
    3. If any conflicts, one batched Haiku call returns all verdicts.
    4. Apply verdicts atomically inside the open transaction.
    """
    if not candidates:
        return 0

    texts_to_embed = [
        f"{c.key}: {_format_memory_value(c)}" for c in candidates
    ]
    embeddings = await embedder.embed_many(texts_to_embed)

    # Bucket candidates. We do the DB lookups sequentially because the
    # session isn't task-safe (see recall service's note on
    # IllegalStateChangeError).
    no_conflict: list[tuple[MemoryCandidate, list[float] | None]] = []
    with_conflict: list[
        tuple[MemoryCandidate, list[float] | None, list[Memory]]
    ] = []
    for c, vec in zip(candidates, embeddings, strict=True):
        existing = await repo.get_active_memories_by_key(
            session, user_id=user_id, key=c.key
        )
        if existing:
            with_conflict.append((c, vec, existing))
        else:
            no_conflict.append((c, vec))

    inserted = 0

    # Pass A: no-conflict candidates go in immediately.
    for c, vec in no_conflict:
        await _insert_no_conflict(
            session,
            candidate=c,
            embedding=vec,
            user_id=user_id,
            source_session=source_session,
            source_turn=source_turn,
        )
        inserted += 1

    # Pass B: batched reconciliation for the conflicting set.
    if with_conflict:
        pairs = [(c, existing[0]) for c, _, existing in with_conflict]
        verdicts = await reconcile_batch(pairs)
        for (c, vec, existing), verdict in zip(with_conflict, verdicts, strict=True):
            result = await _apply_verdict(
                session,
                candidate=c,
                embedding=vec,
                existing_list=existing,
                verdict_result=verdict,
                user_id=user_id,
                source_session=source_session,
                source_turn=source_turn,
            )
            if result is not None:
                inserted += 1

    return inserted


async def ingest_turn(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str | None,
    messages: list[dict[str, Any]],
    timestamp: datetime,
    metadata: dict[str, Any],
) -> uuid.UUID:
    raw_text = _flatten_messages(messages)
    embedding = await embedder.embed_one(raw_text) if raw_text else None
    turn = await repo.insert_turn(
        session,
        session_id=session_id,
        user_id=user_id,
        timestamp=timestamp,
        messages=messages,
        raw_text=raw_text,
        embedding=embedding,
        metadata=metadata,
    )

    n_memories = 0
    if user_id and raw_text:
        candidates = await extract_candidates(raw_text)
        metrics.incr("extraction.candidates.total", len(candidates))
        if not candidates:
            metrics.incr("extraction.empty_turns.total")
        n_memories = await _persist_candidates(
            session,
            candidates=candidates,
            user_id=user_id,
            source_session=session_id,
            source_turn=turn.id,
        )
        metrics.incr("extraction.memories.inserted", n_memories)

    log.info(
        "turn_ingested",
        turn_id=str(turn.id),
        session_id=session_id,
        user_id=user_id,
        n_messages=len(messages),
        n_memories=n_memories,
    )
    return turn.id
