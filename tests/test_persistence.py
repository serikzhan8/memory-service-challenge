"""Persistence test.

We can't easily `docker compose down && up` from inside a unit test, but
we can simulate it: write data, tear down the in-process app + engine,
recreate them, and verify the data is still there. Real cross-restart
verification happens via docker-compose in the eval harness; this test
catches the common regression of "forgot to commit the session" or "kept
state in a singleton".
"""

from __future__ import annotations

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_data_survives_engine_recreation(app_client, sample_turn_payload) -> None:
    write = await app_client.post("/turns", json=sample_turn_payload)
    assert write.status_code == 201

    # Tear down engine + sessionmaker — simulates a restart from the
    # process's in-memory perspective. The DB itself (the durable bit)
    # is untouched.
    from memory_service.storage import db as db_module

    await db_module.dispose()

    from memory_service.main import app

    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as fresh:
            r = await fresh.post(
                "/recall",
                json={
                    "query": "Berlin",
                    "session_id": "post-restart",
                    "user_id": "user-1",
                    "max_tokens": 512,
                },
            )
            assert r.status_code == 200
            assert "Berlin" in r.json()["context"]
