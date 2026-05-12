"""All non-health HTTP routes.

Grouped in one file because they're small and the cross-references (auth
dependency, session scope) are nicer to manage in one place than spread
across five tiny modules.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status

from memory_service.api.auth import require_token
from memory_service.api.schemas import (
    Citation,
    MemoriesOut,
    MemoryOut,
    RecallIn,
    RecallOut,
    SearchHit,
    SearchIn,
    SearchOut,
    TurnIn,
    TurnOut,
)
from memory_service.extraction.ingest import ingest_turn
from memory_service.observability import metrics
from memory_service.recall.service import recall as do_recall
from memory_service.recall.service import search as do_search
from memory_service.storage import repository as repo
from memory_service.storage.db import session_scope

router = APIRouter(dependencies=[Depends(require_token)])


@router.post("/turns", response_model=TurnOut, status_code=status.HTTP_201_CREATED)
async def post_turn(payload: TurnIn) -> TurnOut:
    async with session_scope() as session:
        turn_id = await ingest_turn(
            session,
            session_id=payload.session_id,
            user_id=payload.user_id,
            messages=[m.model_dump() for m in payload.messages],
            timestamp=payload.timestamp,
            metadata=payload.metadata,
        )
    return TurnOut(id=str(turn_id))


@router.post("/recall", response_model=RecallOut)
async def post_recall(payload: RecallIn) -> RecallOut:
    async with session_scope() as session:
        result = await do_recall(
            session,
            query=payload.query,
            user_id=payload.user_id,
            session_id=payload.session_id,
            max_tokens=payload.max_tokens,
        )
    return RecallOut(
        context=result.context,
        citations=[Citation(**c) for c in result.citations],
    )


@router.post("/search", response_model=SearchOut)
async def post_search(payload: SearchIn) -> SearchOut:
    async with session_scope() as session:
        hits = await do_search(
            session,
            query=payload.query,
            user_id=payload.user_id,
            session_id=payload.session_id,
            limit=payload.limit,
        )
    return SearchOut(results=[SearchHit(**h) for h in hits])


@router.get("/users/{user_id}/memories", response_model=MemoriesOut)
async def get_user_memories(user_id: str) -> MemoriesOut:
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id required")
    async with session_scope() as session:
        rows = await repo.list_memories_for_user(session, user_id=user_id)
    return MemoriesOut(
        memories=[
            MemoryOut(
                id=str(m.id),
                type=m.type,
                key=m.key,
                value=m.value,
                confidence=m.confidence,
                polarity=m.polarity,
                source_session=m.source_session,
                source_turn=str(m.source_turn) if m.source_turn else None,
                created_at=m.created_at,
                updated_at=m.updated_at,
                supersedes=str(m.supersedes) if m.supersedes else None,
                superseded_by=str(m.superseded_by) if m.superseded_by else None,
                active=m.active,
                metadata=m.meta or {},
            )
            for m in rows
        ]
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session_id: str) -> Response:
    async with session_scope() as session:
        await repo.delete_session(session, session_id=session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(user_id: str) -> Response:
    async with session_scope() as session:
        await repo.delete_user(session, user_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/metrics")
async def get_metrics() -> dict:
    """Operational metrics snapshot.

    Not part of the contract — added for human review. Exposes:
      - extraction counters (candidates, memories inserted, empty turns)
      - reconciliation verdict counts (supersede/refine/coexist/reject)
      - per-stage recall latencies (p50/p95)
      - rerank top-score histogram (calibration signal)

    Auth-gated like the other endpoints — `Authorization: Bearer <token>`
    required when `MEMORY_AUTH_TOKEN` is set.
    """
    return metrics.snapshot()
