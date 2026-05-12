"""Pytest setup.

Tests run against the live Postgres exposed by `docker compose up db` (or
any pgvector-enabled Postgres reachable via `MEMORY_DATABASE_URL`). Each
test gets a fresh slate by truncating `memories` and `turns` before run.

We do NOT spin up a separate test container — that's slower and adds dep
complexity. The restart-persistence test simulates a restart in-process by
disposing and reconstructing the engine.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

# Stay quiet during tests.
os.environ.setdefault("MEMORY_LOG_LEVEL", "WARNING")
# The startup hook hard-fails without this. Tests don't actually call Anthropic
# (extraction degrades to no-op when the key is bogus), but the boot check
# needs the env var present.
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")
# Skip the v6+ startup credential ping — tests use a fake key.
os.environ.setdefault("MEMORY_SKIP_ANTHROPIC_VALIDATION", "1")
# Don't pre-warm the reranker in tests. Each test's LifespanManager
# re-runs startup hooks; combined with the 1.3GB embedder model already
# loaded, pre-warming the 280MB reranker pushes the 7.6GB Docker host
# into OOM during the full suite. Tests that exercise /recall still
# work — the reranker loads lazily on first call.
os.environ.setdefault("MEMORY_PREWARM_RERANKER", "0")
# Default DSN if the developer didn't export one — matches docker-compose's
# host-mapped port (db is reachable as localhost from the host machine).
os.environ.setdefault(
    "MEMORY_DATABASE_URL", "postgresql+asyncpg://memory:memory@localhost:5432/memory"
)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _ensure_schema() -> None:
    """Apply migrations once for the suite. Idempotent."""
    from alembic import command
    from alembic.config import Config

    here = os.path.dirname(__file__)
    cfg = Config(os.path.join(here, os.pardir, "alembic.ini"))
    cfg.set_main_option("script_location", os.path.join(here, os.pardir, "alembic"))
    command.upgrade(cfg, "head")


@pytest_asyncio.fixture
async def app_client() -> AsyncIterator[AsyncClient]:
    """A fresh httpx ASGI client with lifespan run, against an empty DB."""
    from sqlalchemy import text

    from memory_service.main import app
    from memory_service.storage.db import session_scope

    # Truncate before each test. We do this via a fresh session_scope() — note
    # this is OUTSIDE the lifespan, but the engine is initialised lazily so it
    # works regardless.
    async with session_scope() as s:
        await s.execute(text("DELETE FROM memories"))
        await s.execute(text("DELETE FROM turns"))

    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.fixture
def sample_turn_payload() -> dict:
    return {
        "session_id": "smoke-1",
        "user_id": "user-1",
        "messages": [
            {
                "role": "user",
                "content": "I just moved to Berlin from NYC last month.",
            },
            {"role": "assistant", "content": "Welcome to Berlin!"},
        ],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {},
    }
