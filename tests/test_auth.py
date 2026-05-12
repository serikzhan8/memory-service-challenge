"""Bearer-token auth tests.

The eval harness may set MEMORY_AUTH_TOKEN; we honor it via `Authorization:
Bearer <token>`. These tests pin the four cases:

  1. auth disabled (default)               → no header needed, request succeeds
  2. auth enabled, missing header          → 401
  3. auth enabled, wrong token             → 401
  4. auth enabled, correct token           → 200

The token is read once at module import via pydantic-settings, so we
monkeypatch the settings singleton per test rather than fiddling with env
vars after import.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from memory_service.config import settings


@pytest_asyncio.fixture
async def auth_client(monkeypatch) -> AsyncIterator[AsyncClient]:
    """Same setup as app_client but with auth_token forced to 'secret'."""
    from sqlalchemy import text

    from memory_service.main import app
    from memory_service.storage.db import session_scope

    monkeypatch.setattr(settings, "auth_token", "secret")

    async with session_scope() as s:
        await s.execute(text("DELETE FROM memories"))
        await s.execute(text("DELETE FROM turns"))

    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.mark.asyncio
async def test_auth_unset_allows_unauthenticated(app_client) -> None:
    """Default — no MEMORY_AUTH_TOKEN — endpoints accept unauthenticated requests."""
    r = await app_client.post(
        "/turns",
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [{"role": "user", "content": "hi"}],
            "timestamp": "2025-03-15T10:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 201


@pytest.mark.asyncio
async def test_auth_set_rejects_missing_token(auth_client) -> None:
    """Token set, no Authorization header → 401."""
    r = await auth_client.post(
        "/turns",
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [{"role": "user", "content": "hi"}],
            "timestamp": "2025-03-15T10:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_auth_set_rejects_wrong_token(auth_client) -> None:
    r = await auth_client.post(
        "/turns",
        headers={"Authorization": "Bearer wrong"},
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [{"role": "user", "content": "hi"}],
            "timestamp": "2025-03-15T10:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_auth_set_accepts_correct_token(auth_client) -> None:
    r = await auth_client.post(
        "/turns",
        headers={"Authorization": "Bearer secret"},
        json={
            "session_id": "s1",
            "user_id": "u1",
            "messages": [{"role": "user", "content": "hi"}],
            "timestamp": "2025-03-15T10:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 201


@pytest.mark.asyncio
async def test_health_bypasses_auth(auth_client) -> None:
    """The /health endpoint is intentionally outside the auth-gated router
    (a 503-without-auth would block readiness probes). Verify."""
    r = await auth_client.get("/health")
    assert r.status_code == 200
