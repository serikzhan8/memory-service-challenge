"""Pass-2: reconcile a new memory candidate against existing memories.

For each newly-extracted candidate, we look up active memories with the
same (user_id, key). If any exist, this module decides what to do:

  supersede — new replaces old. Old: active=false, superseded_by=new.id.
              New: supersedes=old.id. The README's primary fact-evolution
              path. Use when the new fact contradicts the old.

  refine    — new is more specific than old; keep one row with the merged
              value. Implemented as supersede with a `refined_from` flag in
              metadata so reviewers can distinguish "actual evolution" from
              "just sharper phrasing".

  coexist   — both stay active. Use for non-mutually-exclusive facts on
              the same key (e.g. "likes Python" and "likes Go" both under
              `interest.likes` if the prompt naively merges them).

  reject    — new is lower confidence and contradicts a high-confidence
              prior. Drop the new candidate.

Why a separate LLM call: the verdict requires reasoning over BOTH
candidates' meaning and the temporal context, which the small string
matches in `_format_memory_value` can't do. A 100-token Claude Haiku call
is cheap (~$0.001 per conflict) and gets the verdict right.

Failure mode: any error → assume supersede if confidences are comparable
(default to "fact evolution"), otherwise coexist. Never raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import structlog

from memory_service.config import settings
from memory_service.extraction.extractor import MemoryCandidate
from memory_service.llm.anthropic_client import call_tool
from memory_service.storage.models import Memory

log = structlog.get_logger()


Verdict = Literal["supersede", "refine", "coexist", "reject"]


@dataclass(slots=True)
class ReconcileResult:
    verdict: Verdict
    merged_value: str | None = None
    reason: str = ""


_RECONCILE_TOOL: dict[str, Any] = {
    "name": "decide_reconciliation",
    "description": (
        "Decide how to reconcile a new memory candidate against an "
        "existing active memory with the same key."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["supersede", "refine", "coexist", "reject"],
                "description": (
                    "supersede = new fact replaces old (e.g. job change). "
                    "refine    = new is a more specific phrasing of old. "
                    "coexist   = both can be true simultaneously. "
                    "reject    = new is lower-quality; drop it."
                ),
            },
            "merged_value": {
                "type": "string",
                "description": (
                    "Required only when verdict=refine. The single, "
                    "canonical value to keep (typically the more "
                    "specific of the two)."
                ),
            },
            "reason": {
                "type": "string",
                "description": "One short sentence explaining the verdict.",
            },
        },
        "required": ["verdict", "reason"],
    },
}


_SYSTEM = """\
You reconcile a new memory candidate against an existing active memory
that shares the same key. Decide one of: supersede, refine, coexist,
reject.

Rules of thumb:
- "I work at Stripe" then later "I just started at Notion" → supersede
  (employment changed; old fact no longer holds).
- "I live in Berlin" then later "I live in Berlin (Kreuzberg)" → refine
  (same fact, more specific phrasing). merged_value = the more specific.
- "I like Python" + "I like Go" → coexist (both can be true; not mutually
  exclusive interests).
- New candidate has confidence 0.5 and contradicts an existing fact at
  confidence 0.95 → reject (new is too uncertain to displace).
- "I'm based in Toronto, not Vancouver" (user retracts) → supersede
  (the new fact is the user's correction).

Default to supersede when the user's most recent statement contradicts
the older one. Default to coexist when both could plausibly be true at
the same time. Use refine sparingly; only when the new value is a
genuine paraphrase of the old.
"""


def _shape(memory_or_candidate: Memory | MemoryCandidate, label: str) -> str:
    if isinstance(memory_or_candidate, Memory):
        return (
            f"{label} (existing, created {memory_or_candidate.created_at.date()}):\n"
            f"  type={memory_or_candidate.type}, "
            f"key={memory_or_candidate.key}, "
            f"value={memory_or_candidate.value!r}, "
            f"polarity={memory_or_candidate.polarity}, "
            f"confidence={memory_or_candidate.confidence:.2f}"
        )
    return (
        f"{label} (new candidate):\n"
        f"  type={memory_or_candidate.type}, "
        f"key={memory_or_candidate.key}, "
        f"value={memory_or_candidate.value!r}, "
        f"polarity={memory_or_candidate.polarity}, "
        f"confidence={memory_or_candidate.confidence:.2f}"
    )


def _fallback(candidate: MemoryCandidate, existing: Memory) -> ReconcileResult:
    """Apply when the LLM call fails. Keep this conservative.

    - If the values are byte-equal, refine (dedup).
    - If the new value is much more confident, supersede.
    - Otherwise coexist (safer than rejecting; reviewers can clean up).
    """
    if candidate.value.strip().lower() == existing.value.strip().lower():
        return ReconcileResult(
            verdict="refine",
            merged_value=existing.value,
            reason="duplicate value (LLM unavailable)",
        )
    if candidate.confidence >= existing.confidence + 0.2:
        return ReconcileResult(
            verdict="supersede",
            reason="new candidate clearly more confident (LLM unavailable)",
        )
    return ReconcileResult(verdict="coexist", reason="LLM unavailable; safe default")


async def reconcile(
    candidate: MemoryCandidate, existing: Memory
) -> ReconcileResult:
    """Decide what to do with a new candidate vs. an existing same-key memory."""
    user_msg = (
        f"Reconcile these two memories about the same user.\n\n"
        f"{_shape(existing, 'EXISTING')}\n\n"
        f"{_shape(candidate, 'NEW')}\n\n"
        f"Call decide_reconciliation with your verdict."
    )
    try:
        result = await call_tool(
            model=settings.model_reconcile,
            system=_SYSTEM,
            user_content=user_msg,
            tool=_RECONCILE_TOOL,
            max_tokens=256,
            temperature=0.0,
        )
    except Exception as e:
        log.warning("reconcile_llm_failed", key=candidate.key, error=str(e))
        return _fallback(candidate, existing)

    verdict = str(result.get("verdict", "")).strip().lower()
    if verdict not in ("supersede", "refine", "coexist", "reject"):
        log.warning("reconcile_bad_verdict", got=verdict)
        return _fallback(candidate, existing)

    return ReconcileResult(
        verdict=verdict,  # type: ignore[arg-type]
        merged_value=result.get("merged_value") or None,
        reason=str(result.get("reason", "")),
    )


# ---------- batched reconciliation ----------
#
# When a turn yields N same-key conflicts, N sequential reconcile() calls
# cost N×~1.3s of latency (one Haiku call each). Batching them into a
# single call drops both latency and cost roughly N-fold. We keep the
# per-conflict reconcile() above for callers that have only one pair —
# and as a fallback when batch parsing fails on individual items.

_RECONCILE_BATCH_TOOL: dict[str, Any] = {
    "name": "decide_reconciliation_batch",
    "description": (
        "Decide how to reconcile each (new, existing) memory pair. Return "
        "one verdict per input pair, in the same order as the input."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "description": (
                    "Exactly one entry per input pair, in the same order."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "pair_index": {
                            "type": "integer",
                            "description": (
                                "0-based index of the input pair this verdict "
                                "applies to. Required for safety when the model "
                                "emits items out of order."
                            ),
                        },
                        "verdict": {
                            "type": "string",
                            "enum": ["supersede", "refine", "coexist", "reject"],
                        },
                        "merged_value": {
                            "type": "string",
                            "description": "Required only when verdict=refine.",
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["pair_index", "verdict", "reason"],
                },
            }
        },
        "required": ["verdicts"],
    },
}


def _batch_user_content(pairs: list[tuple[MemoryCandidate, Memory]]) -> str:
    blocks: list[str] = []
    for i, (cand, existing) in enumerate(pairs):
        blocks.append(
            f"--- PAIR {i} ---\n"
            f"{_shape(existing, 'EXISTING')}\n"
            f"{_shape(cand, 'NEW')}"
        )
    return (
        "Reconcile the following memory pairs. Return one verdict per pair, "
        "using the matching pair_index. Call decide_reconciliation_batch.\n\n"
        + "\n\n".join(blocks)
    )


async def reconcile_batch(
    pairs: list[tuple[MemoryCandidate, Memory]],
) -> list[ReconcileResult]:
    """One LLM call for all conflicts in a turn. Returns one verdict per pair,
    aligned with the input order.

    Failure paths:
      - LLM error → fall back to per-pair `_fallback` (which never raises).
      - Bad shape (missing pair, wrong type, missing pair_index) → fall back
        to `_fallback` for that individual pair only.
    """
    if not pairs:
        return []

    # Single-pair shortcut — no batching gain, and the single-pair prompt
    # is more focused.
    if len(pairs) == 1:
        return [await reconcile(pairs[0][0], pairs[0][1])]

    try:
        result = await call_tool(
            model=settings.model_reconcile,
            system=_SYSTEM,
            user_content=_batch_user_content(pairs),
            tool=_RECONCILE_BATCH_TOOL,
            max_tokens=512 + 64 * len(pairs),
            temperature=0.0,
        )
    except Exception as e:
        log.warning("reconcile_batch_failed", n=len(pairs), error=str(e))
        return [_fallback(c, e_mem) for c, e_mem in pairs]

    raw = result.get("verdicts")
    if not isinstance(raw, list):
        log.warning("reconcile_batch_bad_shape", got=type(raw).__name__)
        return [_fallback(c, e_mem) for c, e_mem in pairs]

    # Index by pair_index so out-of-order responses still align.
    by_index: dict[int, dict] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        idx = item.get("pair_index")
        if isinstance(idx, int) and 0 <= idx < len(pairs):
            by_index[idx] = item

    out: list[ReconcileResult] = []
    for i, (cand, existing) in enumerate(pairs):
        item = by_index.get(i)
        if item is None:
            log.warning("reconcile_batch_missing_pair", index=i)
            out.append(_fallback(cand, existing))
            continue
        verdict = str(item.get("verdict", "")).strip().lower()
        if verdict not in ("supersede", "refine", "coexist", "reject"):
            log.warning("reconcile_batch_bad_verdict", index=i, got=verdict)
            out.append(_fallback(cand, existing))
            continue
        out.append(
            ReconcileResult(
                verdict=verdict,  # type: ignore[arg-type]
                merged_value=item.get("merged_value") or None,
                reason=str(item.get("reason", "")),
            )
        )
    return out
