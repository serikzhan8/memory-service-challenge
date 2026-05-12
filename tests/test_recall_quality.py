"""Self-eval recall-quality runner.

Loads fixtures/recall_quality.yaml, ingests the conversations through the
real /turns endpoint, then runs each probe through /recall and scores it.

Output: per-category pass rate plus an overall score, printed at the end of
the test run. The numbers feed CHANGELOG entries.

The test asserts only that the runner *executed* — not on score thresholds.
We don't want CI to red on a 0.40 baseline; the score itself is the artifact.
The actual quality assertions are made by the human reading CHANGELOG.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "recall_quality.yaml"


def _load_fixture() -> dict:
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _passes(probe: dict, context: str) -> bool:
    text = context.lower()
    if probe.get("expected_empty"):
        # Service should not surface a fact when one wasn't discussed.
        # We check that none of the typical "fact" markers appear — empty
        # context or a non-empty context that lacks the asked-about subject
        # both pass. The simplest correct definition is: no Tier-2 lines
        # were added. We approximate via length.
        return len(context.strip()) == 0

    expected_any = [s.lower() for s in probe.get("expected_any") or []]
    expected_none = [s.lower() for s in probe.get("expected_none") or []]

    if expected_any and not any(s in text for s in expected_any):
        return False
    if expected_none and any(s in text for s in expected_none):
        return False
    return True


@pytest.mark.asyncio
async def test_recall_quality_runner(app_client) -> None:
    fixture = _load_fixture()

    # 1. Ingest all conversations.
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

    # 2. Run probes.
    by_category: dict[str, list[bool]] = defaultdict(list)
    failures: list[tuple[str, str]] = []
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
            failures.append((probe["id"], probe["query"]))

    # 3. Report.
    print("\n=== Recall quality self-eval ===")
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
        print("\n  Failed probes:")
        for pid, q in failures:
            print(f"    [{pid}] {q}")

    if os.environ.get("MEMORY_TEST_DUMP_FAILED"):
        # When debugging, re-query each failed probe and dump the context.
        for probe in fixture["probes"]:
            if (probe["id"], probe["query"]) not in failures:
                continue
            r = await app_client.post(
                "/recall",
                json={
                    "query": probe["query"],
                    "session_id": probe["session_id"],
                    "user_id": probe["user_id"],
                    "max_tokens": 1024,
                },
            )
            print(f"\n  >>> {probe['id']}: {probe['query']!r}")
            print(f"      expected_any={probe.get('expected_any')}")
            print(f"      expected_none={probe.get('expected_none')}")
            print(f"      context:\n{r.json()['context']!r}")

    # No threshold assertion — see module docstring.
