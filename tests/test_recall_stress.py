"""Stress recall-quality runner.

Same runner as `test_recall_quality.py`, just over `fixtures/recall_stress.yaml`.
Probes are tagged with categories that v3+v6 are EXPECTED to strain on
(opinion arcs, indirect inference, multilingual, etc.). Score will not be
100% — the CHANGELOG records what works, what doesn't, and why.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "recall_stress.yaml"


def _passes(probe: dict, context: str) -> bool:
    text = context.lower()
    if probe.get("expected_empty"):
        return len(context.strip()) == 0

    expected_any = [s.lower() for s in probe.get("expected_any") or []]
    expected_none = [s.lower() for s in probe.get("expected_none") or []]

    if expected_any and not any(s in text for s in expected_any):
        return False
    if expected_none and any(s in text for s in expected_none):
        return False
    return True


@pytest.mark.asyncio
async def test_recall_stress_runner(app_client) -> None:
    if not FIXTURE_PATH.exists():
        pytest.skip("stress fixture not present")
    fixture = yaml.safe_load(FIXTURE_PATH.read_text())

    for convo in fixture["conversations"]:
        for sess in convo["sessions"]:
            r = await app_client.post(
                "/turns",
                json={
                    "session_id": sess["session_id"],
                    "user_id": convo["user_id"],
                    "messages": sess["messages"],
                    "timestamp": sess["timestamp"],
                    "metadata": {},
                },
            )
            assert r.status_code == 201, r.text

    by_category: dict[str, list[bool]] = defaultdict(list)
    failures: list[tuple[str, str, str]] = []
    for probe in fixture["probes"]:
        r = await app_client.post(
            "/recall",
            json={
                "query": probe["query"],
                "session_id": probe["session_id"],
                "user_id": probe["user_id"],
                "max_tokens": 1024,
            },
        )
        assert r.status_code == 200
        ctx = r.json()["context"]
        ok = _passes(probe, ctx)
        by_category[probe["category"]].append(ok)
        if not ok:
            failures.append((probe["id"], probe["query"], ctx))

    print("\n=== Recall STRESS self-eval ===")
    overall = 0
    total = 0
    for cat, results in sorted(by_category.items()):
        passed = sum(results)
        n = len(results)
        overall += passed
        total += n
        print(f"  {cat:24s}: {passed}/{n}  ({passed/n:.0%})")
    print(f"  {'OVERALL':24s}: {overall}/{total}  ({overall/total:.0%})")

    if failures and os.environ.get("MEMORY_TEST_VERBOSE"):
        print("\n  Failed probes (id / query):")
        for pid, q, _ in failures:
            print(f"    [{pid}] {q}")

    if os.environ.get("MEMORY_TEST_DUMP_FAILED"):
        for pid, q, ctx in failures:
            print(f"\n  >>> {pid}: {q!r}")
            print(f"      context:\n{ctx!r}")
