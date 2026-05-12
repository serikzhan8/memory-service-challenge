"""Pydantic models for the public HTTP contract.

Shapes match the spec verbatim — we resist the temptation to "improve" the
API. Internal models with extra fields live in storage/models.py.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------- /turns ----------


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["user", "assistant", "tool", "system"]
    content: str = ""
    name: str | None = None


class TurnIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(..., min_length=1, max_length=255)
    user_id: str | None = Field(default=None, max_length=255)
    messages: list[Message]
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnOut(BaseModel):
    id: str


# ---------- /recall ----------


class RecallIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str
    session_id: str
    user_id: str | None = None
    max_tokens: int = Field(default=1024, ge=1, le=32_000)


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallOut(BaseModel):
    context: str
    citations: list[Citation]


# ---------- /search ----------


class SearchIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str
    session_id: str | None = None
    user_id: str | None = None
    limit: int = Field(default=10, ge=1, le=100)


class SearchHit(BaseModel):
    content: str
    score: float
    session_id: str | None = None
    timestamp: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchOut(BaseModel):
    results: list[SearchHit]


# ---------- /users/{user_id}/memories ----------


class MemoryOut(BaseModel):
    id: str
    type: str
    key: str
    value: str
    confidence: float
    polarity: str = "positive"
    source_session: str | None
    source_turn: str | None
    created_at: datetime
    updated_at: datetime
    supersedes: str | None
    superseded_by: str | None
    active: bool
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoriesOut(BaseModel):
    memories: list[MemoryOut]
