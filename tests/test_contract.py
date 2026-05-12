"""Contract tests — endpoint shapes match spec verbatim.

These are the tests the eval harness's smoke-test reproduces. If any of
these regress, the eval will fail before scoring even starts.
"""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_health_returns_200(app_client) -> None:
    r = await app_client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_post_turn_returns_201_with_id(app_client, sample_turn_payload) -> None:
    r = await app_client.post("/turns", json=sample_turn_payload)
    assert r.status_code == 201, r.text
    body = r.json()
    assert "id" in body and isinstance(body["id"], str) and len(body["id"]) > 0


@pytest.mark.asyncio
async def test_post_recall_after_write_returns_relevant_context(
    app_client, sample_turn_payload
) -> None:
    """Synchronous-correctness contract: after POST /turns returns 201,
    the data must be queryable via /recall in the very next call."""
    await app_client.post("/turns", json=sample_turn_payload)
    r = await app_client.post(
        "/recall",
        json={
            "query": "Where does this user live?",
            "session_id": "smoke-2",  # different session, same user
            "user_id": "user-1",
            "max_tokens": 512,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body
    assert isinstance(body["citations"], list)
    # v1 retrieves the raw turn; "Berlin" should appear somewhere.
    assert "Berlin" in body["context"]


@pytest.mark.asyncio
async def test_recall_on_cold_session_returns_empty(app_client) -> None:
    r = await app_client.post(
        "/recall",
        json={
            "query": "anything",
            "session_id": "never-seen",
            "user_id": "ghost",
            "max_tokens": 512,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["context"] == ""
    assert body["citations"] == []


@pytest.mark.asyncio
async def test_search_returns_structured_results(app_client, sample_turn_payload) -> None:
    await app_client.post("/turns", json=sample_turn_payload)
    r = await app_client.post(
        "/search", json={"query": "Berlin", "user_id": "user-1", "limit": 5}
    )
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    assert len(body["results"]) >= 1
    hit = body["results"][0]
    assert "content" in hit and "score" in hit and "session_id" in hit


@pytest.mark.asyncio
async def test_users_memories_endpoint_exists(app_client, sample_turn_payload) -> None:
    """v1 returns an empty list (no extraction yet). The shape must still be
    correct — the eval team will inspect this."""
    await app_client.post("/turns", json=sample_turn_payload)
    r = await app_client.get("/users/user-1/memories")
    assert r.status_code == 200
    body = r.json()
    assert "memories" in body
    assert isinstance(body["memories"], list)


@pytest.mark.asyncio
async def test_delete_session_204(app_client, sample_turn_payload) -> None:
    await app_client.post("/turns", json=sample_turn_payload)
    r = await app_client.delete("/sessions/smoke-1")
    assert r.status_code == 204
    # And the data should be gone.
    r2 = await app_client.post(
        "/search",
        json={"query": "Berlin", "session_id": "smoke-1", "limit": 5},
    )
    assert r2.json()["results"] == []


@pytest.mark.asyncio
async def test_delete_user_204(app_client, sample_turn_payload) -> None:
    await app_client.post("/turns", json=sample_turn_payload)
    r = await app_client.delete("/users/user-1")
    assert r.status_code == 204
    # And the data should be gone for that user.
    r2 = await app_client.post(
        "/search", json={"query": "Berlin", "user_id": "user-1", "limit": 5}
    )
    assert r2.json()["results"] == []
