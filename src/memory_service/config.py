"""Centralised settings.

`MEMORY_*` envvar prefix everywhere except `ANTHROPIC_API_KEY` which keeps
its conventional name so existing tooling and `.env` files work unchanged.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEMORY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # HTTP
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"
    auth_token: str | None = None

    # Database
    database_url: str = "postgresql+asyncpg://memory:memory@db:5432/memory"

    # Anthropic — model overrides only; the API key uses ANTHROPIC_API_KEY by
    # convention (read directly via the anthropic SDK).
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    model_extract: str = "claude-sonnet-4-6"
    model_reconcile: str = "claude-haiku-4-5"
    model_query: str = "claude-haiku-4-5"

    # Embedding & retrieval. v1 uses the embedding model only.
    embed_model: str = "BAAI/bge-large-en-v1.5"
    embed_dim: int = 1024
    rerank_model: str = "BAAI/bge-reranker-base"

    # Recall pipeline knobs (used from v4+; included now so envs are stable).
    recall_top_k: int = 20
    recall_rrf_k: int = 60
    recall_default_max_tokens: int = 1024
    identity_tier_token_cap: int = 200

    # Test escape hatch — when set, the lifespan hook skips the startup
    # Anthropic credential ping. The eval team never sets this; the test
    # suite sets it via conftest so unit tests don't need a real key.
    skip_anthropic_validation: bool = False

    # Whether the reranker (~280MB ONNX) is loaded at startup. Default-on
    # so production /recall doesn't pay a 60s cold-load on the first
    # request. Tests set this to false to keep memory below the 7.6GB
    # Docker limit when running pytest against the full suite (which
    # also holds the embedder, Postgres, and per-test state in memory).
    prewarm_reranker: bool = True


settings = Settings()
