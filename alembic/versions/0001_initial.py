"""initial schema: turns, memories, indexes, pgvector extension

Revision ID: 0001_initial
Revises:
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None

EMBED_DIM = 1024


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "turns",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("session_id", sa.String(255), nullable=False),
        sa.Column("user_id", sa.String(255), nullable=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("messages", JSONB, nullable=False),
        sa.Column("raw_text", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBED_DIM), nullable=True),
        sa.Column("metadata", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_turns_session_id", "turns", ["session_id"])
    op.create_index("ix_turns_user_id", "turns", ["user_id"])
    op.create_index("ix_turns_session_timestamp", "turns", ["session_id", "timestamp"])
    op.execute(
        "CREATE INDEX ix_turns_embedding_ivfflat ON turns "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )
    op.execute(
        "CREATE INDEX ix_turns_raw_text_fts ON turns "
        "USING gin (to_tsvector('english', raw_text))"
    )

    op.create_table(
        "memories",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("key", sa.String(255), nullable=False),
        sa.Column("value", sa.Text, nullable=False),
        sa.Column("polarity", sa.String(16), nullable=False, server_default="positive"),
        sa.Column("confidence", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("embedding", Vector(EMBED_DIM), nullable=True),
        sa.Column("source_session", sa.String(255), nullable=True),
        sa.Column(
            "source_turn",
            UUID(as_uuid=True),
            sa.ForeignKey("turns.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("supersedes", UUID(as_uuid=True), sa.ForeignKey("memories.id"), nullable=True),
        sa.Column(
            "superseded_by", UUID(as_uuid=True), sa.ForeignKey("memories.id"), nullable=True
        ),
        sa.Column("active", sa.Boolean, nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("metadata", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    )
    op.create_index("ix_memories_user_key_active", "memories", ["user_id", "key", "active"])
    op.create_index("ix_memories_user_active", "memories", ["user_id", "active"])
    op.execute(
        "CREATE INDEX ix_memories_embedding_ivfflat ON memories "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )
    op.execute(
        "CREATE INDEX ix_memories_value_fts ON memories "
        "USING gin (to_tsvector('english', value))"
    )


def downgrade() -> None:
    op.drop_table("memories")
    op.drop_table("turns")
    op.execute("DROP EXTENSION IF EXISTS vector")
