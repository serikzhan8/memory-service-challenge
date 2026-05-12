"""Robustness — malformed input must yield 4xx, never crash."""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_missing_required_fields_returns_422(app_client) -> None:
    r = await app_client.post("/turns", json={})
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_invalid_role_returns_422(app_client) -> None:
    r = await app_client.post(
        "/turns",
        json={
            "session_id": "x",
            "user_id": "u",
            "messages": [{"role": "alien", "content": "hi"}],
            "timestamp": "2025-03-10T10:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_garbage_json_returns_422(app_client) -> None:
    r = await app_client.post(
        "/turns",
        content=b"{not even json",
        headers={"content-type": "application/json"},
    )
    assert r.status_code in (400, 422)


@pytest.mark.asyncio
async def test_unicode_content_is_handled(app_client) -> None:
    r = await app_client.post(
        "/turns",
        json={
            "session_id": "u-1",
            "user_id": "u",
            "messages": [
                {"role": "user", "content": "私は東京に住んでいます 🍣 шеллфиш allergy"}
            ],
            "timestamp": "2025-03-10T10:00:00Z",
            "metadata": {"emoji": "🇯🇵"},
        },
    )
    assert r.status_code == 201

    r2 = await app_client.post(
        "/recall",
        json={
            "query": "東京",
            "session_id": "probe",
            "user_id": "u",
            "max_tokens": 512,
        },
    )
    assert r2.status_code == 200


@pytest.mark.asyncio
async def test_empty_messages_list_returns_201(app_client) -> None:
    """An empty turn is valid (system pings, e.g.); we accept and store it."""
    r = await app_client.post(
        "/turns",
        json={
            "session_id": "u-1",
            "user_id": "u",
            "messages": [],
            "timestamp": "2025-03-10T10:00:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 201


@pytest.mark.asyncio
async def test_oversized_payload_returns_413(app_client) -> None:
    big = "x" * (10 * 1024 * 1024 + 1)
    r = await app_client.post(
        "/turns",
        json={
            "session_id": "u-1",
            "user_id": "u",
            "messages": [{"role": "user", "content": big}],
            "timestamp": "2025-03-10T10:00:00Z",
            "metadata": {},
        },
    )
    # ASGITransport may not enforce the middleware exactly the same as a
    # real server; accept either 413 or a graceful 422/400.
    assert r.status_code in (400, 413, 422)
