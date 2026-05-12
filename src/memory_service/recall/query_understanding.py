"""Stage 1: query understanding.

A small Claude Haiku call that turns the user's recall query into a
structured plan we can dispatch across the retrieval strategies:

  intent         — fact_lookup | context | open
  target_keys    — canonical memory keys the query is asking about
                   (e.g. "where do they live" → ["location.current"])
  entities       — proper-noun-ish mentions to use for entity expansion
                   (e.g. "the user with dog Biscuit" → ["Biscuit"])
  hyde_answer    — a hypothetical ideal answer; embedded alongside the
                   raw query to bias semantic retrieval toward
                   plausible-completion phrasings

Why a separate stage and not just embed-the-query: pure semantic search
under-performs on (a) keyword-heavy queries ("dog's name?") where exact
token overlap matters, and (b) queries phrased as natural questions
where a hypothetical answer's phrasing is closer to stored memory text
than the question is. HyDE-lite handles (b); the explicit `target_keys`
+ `entities` outputs handle (a).

Failure mode: any error returns a neutral plan (raw query, no targets,
no entities, no HyDE). Recall continues with embedding + FTS only — no
crash, no quality cliff.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from memory_service.config import settings
from memory_service.extraction.prompts import CANONICAL_KEYS
from memory_service.llm.anthropic_client import call_tool

log = structlog.get_logger()


@dataclass(slots=True)
class QueryPlan:
    intent: str = "open"
    target_keys: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    hyde_answer: str = ""
    # "current" (default), "previous" (asking about historical state), or
    # "any" (both are relevant). This is the small but load-bearing signal
    # that lets recall surface superseded memories when the user asks
    # about "previous" or "old" facts. Without it, supersession nukes
    # history from /recall.
    temporal: str = "current"

    @property
    def is_neutral(self) -> bool:
        """True when query understanding produced no useful signal — the
        recall pipeline should treat the query as a generic semantic match."""
        return not (self.target_keys or self.entities or self.hyde_answer)


_QUERY_TOOL: dict[str, Any] = {
    "name": "plan_recall",
    "description": (
        "Plan how to recall context for the upcoming agent turn. Return a "
        "structured plan with intent, target memory keys, mentioned "
        "entities, and a one-sentence hypothetical answer (HyDE)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": ["fact_lookup", "context", "open"],
                "description": (
                    "fact_lookup = single specific fact requested. "
                    "context = wants conversational background. "
                    "open = exploratory / unclear."
                ),
            },
            "target_keys": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Canonical dotted memory keys the query targets. Use "
                    "the predefined keys when applicable; empty list if "
                    "the query has no specific target."
                ),
            },
            "entities": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Proper nouns or named entities mentioned in the query "
                    "(people, places, pet names). Used for entity-expansion "
                    "retrieval."
                ),
            },
            "hyde_answer": {
                "type": "string",
                "description": (
                    "A short, plausible hypothetical answer (one sentence) "
                    "to embed alongside the query to bias semantic retrieval. "
                    "Empty string if the query is too open-ended for a "
                    "concrete hypothetical."
                ),
            },
            "temporal": {
                "type": "string",
                "enum": ["current", "previous", "any"],
                "description": (
                    "current = asking about the user's current state (default). "
                    "previous = asking about historical/superseded state "
                    "(e.g. 'what WAS the user's previous employer?'). "
                    "any = both current and historical are relevant "
                    "(e.g. 'has the user ever lived in NYC?')."
                ),
            },
        },
        "required": ["intent", "target_keys", "entities", "hyde_answer", "temporal"],
    },
}


_SYSTEM = f"""\
You produce a structured retrieval plan for a memory service that recalls
facts about a user.

Goal: turn the user's recall query into routing signals — what the query
is asking for, which memory keys to look up directly, which entities to
expand on, and a hypothetical answer (HyDE) to bias semantic search.

Canonical memory keys (use when applicable; otherwise leave target_keys
empty):
{chr(10).join(f"- {k}" for k in CANONICAL_KEYS)}

Examples:

QUERY: "Where does this user live?"
PLAN: intent=fact_lookup, target_keys=["location.current"], entities=[],
      hyde_answer="The user lives in <city>.", temporal="current"

QUERY: "What was the user's previous employer?"
PLAN: intent=fact_lookup, target_keys=["employment.current", "employment.previous"],
      entities=[], hyde_answer="The user's previous employer was <company>.",
      temporal="previous"
NOTE: query asks about prior state, so include the superseded version of
employment.current as well as employment.previous.

QUERY: "Has the user ever lived in NYC?"
PLAN: intent=fact_lookup, target_keys=["location.current", "location.previous"],
      entities=["NYC"], hyde_answer="The user has/has not lived in NYC.",
      temporal="any"

QUERY: "What's the user's pet's name?"
PLAN: intent=fact_lookup, target_keys=["pet.name"], entities=[],
      hyde_answer="The user has a pet named <name>.", temporal="current"

QUERY: "What city does the user with the dog Biscuit live in?"
PLAN: intent=fact_lookup, target_keys=["location.current"], entities=["Biscuit"],
      hyde_answer="The user lives in <city>."

QUERY: "Plan dinner that respects the user's dietary needs."
PLAN: intent=fact_lookup, target_keys=["dietary.preference", "dietary.allergy"],
      entities=[], hyde_answer="The user is allergic to <X> and prefers <Y>."

QUERY: "What's the user's favorite programming language?"
PLAN: intent=fact_lookup, target_keys=["interest.likes"], entities=[],
      hyde_answer="The user prefers <language>."
NOTE: emit the plan even when the answer might not exist — retrieval will
naturally return nothing if the user never discussed the topic.

QUERY: "Tell me about the user's recent week."
PLAN: intent=context, target_keys=[], entities=[],
      hyde_answer="Recently the user has been doing <X>."

Always call the plan_recall tool, even when the query is generic.
"""


async def plan_query(query: str) -> QueryPlan:
    """Run Stage 1 against the query. Always returns a QueryPlan; never raises."""
    if not query.strip():
        return QueryPlan()

    try:
        result = await call_tool(
            model=settings.model_query,
            system=_SYSTEM,
            user_content=f"QUERY: {query!r}\nProduce the plan.",
            tool=_QUERY_TOOL,
            max_tokens=512,
            temperature=0.0,
        )
    except Exception as e:
        log.warning("query_understanding_failed", error=str(e))
        return QueryPlan()

    return QueryPlan(
        intent=str(result.get("intent", "open")),
        target_keys=[str(k) for k in result.get("target_keys") or []],
        entities=[str(e) for e in result.get("entities") or []],
        hyde_answer=str(result.get("hyde_answer", "")),
        temporal=str(result.get("temporal", "current")),
    )
