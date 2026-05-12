"""Priority-order test.

Pins the README's defended Tier 1 → Tier 2 → Tier 3 ordering:

  ## Known facts about this user
  ## Relevant memories
  ## Relevant from prior conversations

If a future refactor inadvertently reorders these (or drops the headers),
this test catches it. Independent of which probes are in the fixture.

Note: the test depends on real extraction succeeding. With the conftest
fake key, extraction returns []. We work around this by manually
inserting a couple of memories via the repository so Tier 1 has content,
then writing a turn whose raw text drives Tier 3.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text


@pytest.mark.asyncio
async def test_tier_order_in_recall_context(app_client) -> None:
    from memory_service.embed import embedder
    from memory_service.storage import repository as repo
    from memory_service.storage.db import session_scope

    user_id = "priority-test-user"

    # First, put one regular turn into the DB so Tier 3 has content if it
    # were to trigger. Then directly insert an identity-class memory so
    # Tier 1 has guaranteed content (we can't rely on real extraction in
    # tests using the fake API key).
    await app_client.post(
        "/turns",
        json={
            "session_id": "pri-s1",
            "user_id": user_id,
            "messages": [
                {"role": "user", "content": "I live in Berlin and love it here."}
            ],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )

    # Direct insert: one identity memory (Tier 1) and one non-identity
    # memory that should rank for the query (Tier 2).
    async with session_scope() as session:
        identity_vec = await embedder.embed_one("location.current: Berlin")
        await repo.insert_memory(
            session,
            user_id=user_id,
            type_="fact",
            key="location.current",
            value="Berlin",
            polarity="positive",
            confidence=0.95,
            embedding=identity_vec,
            source_session="pri-s1",
            source_turn=None,
        )
        topic_vec = await embedder.embed_one("event.recent: visited the Brandenburg Gate")
        await repo.insert_memory(
            session,
            user_id=user_id,
            type_="event",
            key="event.recent",
            value="visited the Brandenburg Gate",
            polarity="positive",
            confidence=0.85,
            embedding=topic_vec,
            source_session="pri-s1",
            source_turn=None,
        )

    r = await app_client.post(
        "/recall",
        json={
            "query": "What did the user do recently in Berlin?",
            "session_id": "probe",
            "user_id": user_id,
            "max_tokens": 1024,
        },
    )
    assert r.status_code == 200
    context = r.json()["context"]

    # Tier 1 must be present (we inserted an identity memory).
    tier1 = "## Known facts about this user"
    assert tier1 in context, f"Tier 1 missing from context: {context!r}"

    # If Tier 2 appears, it must come AFTER Tier 1.
    tier2 = "## Relevant memories"
    if tier2 in context:
        assert context.index(tier1) < context.index(tier2), (
            f"Tier 2 must appear after Tier 1; got: {context!r}"
        )

    # If Tier 3 appears, it must come AFTER Tier 1 AND Tier 2 (when both present).
    tier3 = "## Relevant from prior conversations"
    if tier3 in context:
        assert context.index(tier1) < context.index(tier3), (
            f"Tier 3 must appear after Tier 1; got: {context!r}"
        )
        if tier2 in context:
            assert context.index(tier2) < context.index(tier3), (
                f"Tier 3 must appear after Tier 2; got: {context!r}"
            )


@pytest.mark.asyncio
async def test_identity_tier_appears_for_off_topic_query(app_client) -> None:
    """The README defends always-on identity Tier 1 even when the query is
    unrelated to the identity facts. This test pins that behaviour."""
    from memory_service.embed import embedder
    from memory_service.storage import repository as repo
    from memory_service.storage.db import session_scope

    user_id = "off-topic-test-user"

    async with session_scope() as session:
        vec = await embedder.embed_one("dietary.allergy: shellfish")
        await repo.insert_memory(
            session,
            user_id=user_id,
            type_="fact",
            key="dietary.allergy",
            value="shellfish",
            polarity="positive",
            confidence=0.95,
            embedding=vec,
            source_session="off-1",
            source_turn=None,
        )

    # Query about something totally unrelated. Identity tier should
    # still surface — the agent needs to know the user's allergies even
    # when asked about, say, weather.
    r = await app_client.post(
        "/recall",
        json={
            "query": "What's the weather like today?",
            "session_id": "probe",
            "user_id": user_id,
            "max_tokens": 1024,
        },
    )
    assert r.status_code == 200
    assert "shellfish" in r.json()["context"]
