"""Concurrent-session isolation.

Two different users with overlapping topics. Recall scoped to user-A must
never surface user-B's data, and vice versa. Same-user-across-sessions
*should* return data — that's the whole point of cross-session memory.
"""

from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_users_do_not_bleed(app_client) -> None:
    await app_client.post(
        "/turns",
        json={
            "session_id": "alice-1",
            "user_id": "alice",
            "messages": [
                {"role": "user", "content": "I live in Berlin and have a dog named Biscuit."}
            ],
            "timestamp": "2025-03-10T10:00:00Z",
            "metadata": {},
        },
    )
    await app_client.post(
        "/turns",
        json={
            "session_id": "bob-1",
            "user_id": "bob",
            "messages": [
                {"role": "user", "content": "I live in Tokyo and have a cat named Mochi."}
            ],
            "timestamp": "2025-03-10T11:00:00Z",
            "metadata": {},
        },
    )

    r_alice = await app_client.post(
        "/recall",
        json={
            "query": "Where does this user live?",
            "session_id": "alice-probe",
            "user_id": "alice",
            "max_tokens": 512,
        },
    )
    assert "Berlin" in r_alice.json()["context"]
    assert "Tokyo" not in r_alice.json()["context"]

    r_bob = await app_client.post(
        "/recall",
        json={
            "query": "Where does this user live?",
            "session_id": "bob-probe",
            "user_id": "bob",
            "max_tokens": 512,
        },
    )
    assert "Tokyo" in r_bob.json()["context"]
    assert "Berlin" not in r_bob.json()["context"]


@pytest.mark.asyncio
async def test_same_user_across_sessions_recalls(app_client) -> None:
    """Cross-session memory works for the same user — the entire point."""
    await app_client.post(
        "/turns",
        json={
            "session_id": "alice-s1",
            "user_id": "alice",
            "messages": [
                {"role": "user", "content": "I'm allergic to shellfish, important to remember."}
            ],
            "timestamp": "2025-03-10T10:00:00Z",
            "metadata": {},
        },
    )
    r = await app_client.post(
        "/recall",
        json={
            "query": "What is the user allergic to?",
            "session_id": "alice-s2-different-session",
            "user_id": "alice",
            "max_tokens": 512,
        },
    )
    assert "shellfish" in r.json()["context"].lower()
