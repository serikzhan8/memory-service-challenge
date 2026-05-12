"""Liveness / readiness.

Returns 200 only when:
  1. The DB is reachable (a trivial `SELECT 1`).
  2. The embedder has been loaded once at startup.

Until both conditions hold, returns 503 — the eval's `until curl -sf
/health; do sleep 1; done` loop will wait us out cleanly.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text

from memory_service.embed import embedder
from memory_service.storage.db import session_scope

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    try:
        async with session_scope() as session:
            await session.execute(text("SELECT 1"))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"db_unreachable: {e!s}"
        )
    if not embedder.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="embedder_not_ready"
        )
    return {"status": "ok"}
