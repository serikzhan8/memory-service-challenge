"""Pass-1 memory extraction: turn text → list[MemoryCandidate].

Calls Claude with `RECORD_MEMORIES_TOOL` forced. Returns a list of
candidates that the caller (`ingest.py`) embeds and persists.

Pass-2 (reconciliation against existing memories) lands in v3 and lives
in `reconciler.py`; v2 inserts every candidate as an active memory with no
supersession logic. That means duplicates are possible (e.g. "Berlin" stated
twice produces two memory rows). v3 fixes this; v2 accepts the cost as part
of the iteration history.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from memory_service.config import settings
from memory_service.extraction.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    RECORD_MEMORIES_TOOL,
)
from memory_service.llm.anthropic_client import call_tool

log = structlog.get_logger()


@dataclass(slots=True)
class MemoryCandidate:
    type: str
    key: str
    value: str
    polarity: str
    confidence: float
    evidence_span: str | None = None
    implicit: bool = False


_VALID_TYPES = {"fact", "preference", "opinion", "event", "relationship"}
_VALID_POLARITIES = {"positive", "negative", "uncertain"}


def _coerce(c: dict) -> MemoryCandidate | None:
    """Defensive parse — Claude usually obeys the schema, but never trust
    a model's output to be perfectly typed."""
    try:
        type_ = str(c.get("type", "")).strip().lower()
        key = str(c.get("key", "")).strip()
        value = str(c.get("value", "")).strip()
        polarity = str(c.get("polarity", "positive")).strip().lower()
        confidence = float(c.get("confidence", 0.5))
        evidence_span = c.get("evidence_span")
        implicit = bool(c.get("implicit", False))
    except (TypeError, ValueError):
        return None

    if type_ not in _VALID_TYPES:
        return None
    if not key or not value:
        return None
    if polarity not in _VALID_POLARITIES:
        polarity = "positive"
    if not 0.0 <= confidence <= 1.0:
        confidence = max(0.0, min(1.0, confidence))

    return MemoryCandidate(
        type=type_,
        key=key,
        value=value,
        polarity=polarity,
        confidence=confidence,
        evidence_span=str(evidence_span) if evidence_span else None,
        implicit=implicit,
    )


async def extract_candidates(turn_text: str) -> list[MemoryCandidate]:
    """Run extraction on a flattened turn. Returns [] on any failure.

    Failure modes — all log a warning and return [] so the surrounding
    transaction still commits the turn (degraded extraction, never a
    crash):
      - Anthropic 5xx after retries
      - tool_use parse error
      - candidates list missing or wrong shape
    """
    if not turn_text.strip():
        return []

    try:
        result = await call_tool(
            model=settings.model_extract,
            system=EXTRACTION_SYSTEM_PROMPT,
            user_content=turn_text,
            tool=RECORD_MEMORIES_TOOL,
            max_tokens=2048,
            temperature=0.0,
        )
    except Exception as e:
        log.warning("extraction_llm_failed", error=str(e))
        return []

    raw_candidates = result.get("candidates")
    if not isinstance(raw_candidates, list):
        log.warning("extraction_bad_shape", got=type(raw_candidates).__name__)
        return []

    out: list[MemoryCandidate] = []
    for raw in raw_candidates:
        if not isinstance(raw, dict):
            continue
        cand = _coerce(raw)
        if cand is not None:
            out.append(cand)

    log.info("extraction_done", n_candidates=len(out))
    return out
