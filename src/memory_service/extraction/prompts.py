"""Extraction prompt + tool schema.

Two design choices that drive prompt content:

1. Output is via forced tool_use, so the prompt body is *just* about *what*
   to extract — schema enforcement and JSON shape live in the tool input
   schema. This keeps the prompt focused.

2. The few-shot section covers all five surfaces the README claims:
   stable facts, preferences, opinions, implicit, and within-turn
   corrections. Each gets one example. The examples are written so the
   model can pattern-match without overfitting — short, concrete, varied.

The canonical key list is opinionated but extensible. The model is told to
*invent* a key when no canonical fit; we don't penalize that.
"""

from __future__ import annotations

from typing import Any

CANONICAL_KEYS = [
    # identity / location / employment
    "location.current",
    "location.previous",
    "employment.current",
    "employment.previous",
    "employment.role",
    # household / relationships
    "pet.name",
    "pet.species",
    "relationship.spouse",
    "relationship.partner",
    "relationship.family",
    # body / health
    "dietary.preference",
    "dietary.allergy",
    "attribute.physical",
    # interests / opinions
    "interest.likes",
    "interest.dislikes",
    "preference.communication_style",
    # events
    "event.scheduled",
    "event.recent",
]


EXTRACTION_SYSTEM_PROMPT = f"""\
You extract structured memories from a conversation turn between a user and
an AI assistant. Your output drives a long-term memory store that the
assistant uses to recall facts about the user across sessions.

Extract atomic memory candidates representing facts, preferences, opinions,
events, or relationships **about the user** — not about the assistant.

What to extract:
1. **Stable personal facts** — location, employment, family, pets,
   allergies, physical attributes.
2. **Preferences and opinions** — what the user likes, dislikes, prefers,
   or believes. Use polarity=negative for "I don't drink coffee" style
   negations.
3. **Events** — scheduled meetings, plans, recent occurrences relevant to
   future conversations.
4. **Implicit facts** — derive obvious facts from context. "Walking
   Biscuit this morning" implies the user has a pet named Biscuit. Mark
   `implicit=true` and use a confidence around 0.7.
5. **Within-turn corrections** — when the user retracts within the same
   turn ("Actually, I meant Tuesday not Thursday", "Sorry, I work at
   Notion not Stripe"), emit ONLY the corrected fact. NEVER emit the
   retracted version. This is critical.

Use these canonical keys when applicable; invent a new dotted key
otherwise:
{chr(10).join(f"- {k}" for k in CANONICAL_KEYS)}

Confidence guidance:
- 0.95 — explicit user statement ("I live in Berlin")
- 0.85 — strong implication or paraphrase
- 0.70 — implicit fact derived from context
- 0.50 — inferred from indirect cues; flag with implicit=true

Polarity:
- positive — fact holds ("user has a dog")
- negative — explicit negation ("user doesn't drink coffee")
- uncertain — user expressed doubt ("I might move to Berlin")

DO NOT extract:
- Facts about the assistant.
- Information clearly retracted by the user within the same turn.
- Generic or world-knowledge claims ("the weather is nice", "Python is a
  programming language") unless they describe a user preference.
- Hypotheticals ("what if I lived in Berlin?") unless the user confirms
  the hypothesis as true.
- Greetings, pleasantries, meta-conversation.

If the turn contains nothing extractable, return an empty candidates list
— this is a valid and common outcome.

Examples:

[Example 1 — explicit fact]
USER: I just moved to Berlin from NYC last month, loving it so far.
Output:
- type=fact, key=location.current, value="Berlin", polarity=positive, confidence=0.95, implicit=false
- type=event, key=location.previous, value="NYC", polarity=positive, confidence=0.85, implicit=false

[Example 2 — implicit + negation]
USER: Walking Biscuit this morning was peaceful. I don't drink coffee, so the cafés feel less appealing.
Output:
- type=fact, key=pet.name, value="Biscuit", polarity=positive, confidence=0.7, implicit=true
- type=preference, key=dietary.preference, value="coffee", polarity=negative, confidence=0.95, implicit=false

[Example 3 — within-turn correction]
USER: Schedule the meeting for Thursday at 3pm. Actually wait, I meant Tuesday at 3pm — Thursday I'm out.
Output:
- type=event, key=event.scheduled, value="meeting Tuesday 3pm", polarity=positive, confidence=0.95, implicit=false
(NOTE: do NOT emit Thursday — it was retracted.)

[Example 4 — preference]
USER: I prefer concise, direct answers. Skip the preamble.
Output:
- type=preference, key=preference.communication_style, value="concise, direct, no preamble", polarity=positive, confidence=0.95, implicit=false

[Example 5 — nothing to extract]
USER: Thanks, that was helpful!
Output: (empty list)

[Example 6 — allergy stated as a constraint within a request]
USER: Can you suggest a restaurant? I'm allergic to shellfish so nothing seafood-heavy.
Output:
- type=fact, key=dietary.allergy, value="shellfish", polarity=positive, confidence=0.95, implicit=false
NOTE: allergies, dietary restrictions, and other stable health facts MUST be
extracted even when stated as a side-constraint inside a request. They are
stable facts about the user, not situational preferences.

[Example 7 — implicit physical attribute]
USER: Hold on, let me grab my reading glasses — the menu pdf is too small.
Output:
- type=fact, key=attribute.physical, value="wears reading glasses", polarity=positive, confidence=0.7, implicit=true
NOTE: aside mentions of body, health, or physical attributes — glasses,
hearing aids, mobility aids, chronic conditions — are stable facts and
should always be extracted, even when the user mentions them in passing.

Call the `record_memories` tool with your candidates.
"""


RECORD_MEMORIES_TOOL: dict[str, Any] = {
    "name": "record_memories",
    "description": (
        "Record extracted memory candidates from a conversation turn. "
        "Each candidate is one atomic fact, preference, opinion, event, or "
        "relationship about the user."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": [
                                "fact",
                                "preference",
                                "opinion",
                                "event",
                                "relationship",
                            ],
                            "description": "Memory category.",
                        },
                        "key": {
                            "type": "string",
                            "description": (
                                "Canonical dotted key (e.g. 'location.current') "
                                "or a new dotted key if none of the canonical "
                                "options fit."
                            ),
                        },
                        "value": {
                            "type": "string",
                            "description": (
                                "The fact's value. Keep it concise and "
                                "human-readable (e.g. 'Berlin', 'Notion (PM)', "
                                "'allergic to shellfish')."
                            ),
                        },
                        "polarity": {
                            "type": "string",
                            "enum": ["positive", "negative", "uncertain"],
                        },
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "evidence_span": {
                            "type": "string",
                            "description": (
                                "A short verbatim or near-verbatim excerpt "
                                "from the turn that supports this memory."
                            ),
                        },
                        "implicit": {
                            "type": "boolean",
                            "description": (
                                "True when the fact was inferred rather than "
                                "explicitly stated by the user."
                            ),
                        },
                    },
                    "required": [
                        "type",
                        "key",
                        "value",
                        "polarity",
                        "confidence",
                    ],
                },
            }
        },
        "required": ["candidates"],
    },
}
