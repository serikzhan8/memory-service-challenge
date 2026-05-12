"""Diagnostic script — print extracted memories for each user in the
fixture so I can see what the LLM produced.

Not part of the default test suite (skipped unless MEMORY_DEBUG=1) — it
exists for human-review iteration only. Costs an extra ~$0.20 in
Anthropic API calls.

Run with:
  MEMORY_DEBUG=1 pytest tests/debug_memories.py -v -s
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMORY_DEBUG"),
    reason="diagnostic script; set MEMORY_DEBUG=1 to run",
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "recall_quality.yaml"


@pytest.mark.asyncio
async def test_dump_memories(app_client) -> None:
    fixture = yaml.safe_load(FIXTURE.read_text())

    user_ids = sorted({c["user_id"] for c in fixture["conversations"]})

    # Ingest everything.
    for convo in fixture["conversations"]:
        for sess in convo["sessions"]:
            await app_client.post(
                "/turns",
                json={
                    "session_id": sess["session_id"],
                    "user_id": convo["user_id"],
                    "messages": sess["messages"],
                    "timestamp": sess["timestamp"],
                    "metadata": {},
                },
            )

    print("\n=== Extracted memories by user ===")
    for uid in user_ids:
        r = await app_client.get(f"/users/{uid}/memories")
        body = r.json()
        print(f"\n--- {uid} ({len(body['memories'])} memories) ---")
        for m in body["memories"]:
            print(
                f"  [{m['type']}] {m['key']} = {m['value']!r}  "
                f"(conf={m['confidence']:.2f}, polarity={m['polarity']}, "
                f"active={m['active']})"
            )
