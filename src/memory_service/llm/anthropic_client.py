"""Anthropic API wrapper.

Thin layer over the official `anthropic` SDK. Exposes one helper —
`call_tool` — that runs a structured-output call (tool_use forced) and
parses the tool-call input back to a Python dict.

Why this exists:
- Centralised retry policy. Anthropic 5xx and rate-limits are best handled
  with tenacity at the call site, not inside every caller.
- Structured-output convention. We always force tool_use; this keeps the
  parsing path uniform and avoids JSON-from-prose gymnastics.
- Latency telemetry. Each call logs duration + token usage so the
  CHANGELOG entries can cite real numbers.
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

import anthropic
import structlog
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import logging

from memory_service.config import settings

log = structlog.get_logger()

# Errors worth retrying. We don't retry overloaded errors infinitely; three
# attempts with exponential backoff is the sweet spot.
_RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)


@lru_cache(maxsize=1)
def _client() -> anthropic.AsyncAnthropic:
    if not settings.anthropic_api_key:
        # We hard-fail at startup, so this should never trip in practice.
        raise RuntimeError("ANTHROPIC_API_KEY is not configured")
    return anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)


async def call_tool(
    *,
    model: str,
    system: str,
    user_content: str,
    tool: dict[str, Any],
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Call Claude with tool_use forced, return the parsed tool input.

    Forced tool_use guarantees the model emits the structured payload — no
    fallback to "model decided to chat instead". If for some reason no
    tool_use block is returned, raises ValueError so the caller can decide
    whether to fall back.

    The retry policy lives here, not in the caller, so every LLM call gets
    the same treatment.
    """
    client = _client()
    started = time.perf_counter()

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
        retry=retry_if_exception_type(_RETRYABLE),
        before_sleep=before_sleep_log(logging.getLogger("memory.llm"), logging.WARNING),
        reraise=True,
    ):
        with attempt:
            response = await client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]},
                messages=[{"role": "user", "content": user_content}],
            )

    elapsed_ms = int((time.perf_counter() - started) * 1000)

    # Parse the tool_use block from the response.
    for block in response.content:
        if block.type == "tool_use" and block.name == tool["name"]:
            log.info(
                "llm_call",
                model=model,
                tool=tool["name"],
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_ms=elapsed_ms,
            )
            return dict(block.input)

    raise ValueError(
        f"no tool_use block in response (stop_reason={response.stop_reason})"
    )


async def validate_credentials() -> tuple[bool, str | None]:
    """Probe Anthropic once at startup to surface bad credentials early.

    Returns:
      (True, None)   on success — key works.
      (False, msg)   on authentication failure (401). Caller should refuse to boot.
      (True, msg)    on connection/timeout/transient errors — boot in degraded
                     mode and log a warning. We don't want a flaky upstream to
                     keep the service down indefinitely.
    """
    try:
        await _client().messages.create(
            model=settings.model_query,
            max_tokens=1,
            messages=[{"role": "user", "content": "ping"}],
        )
        return True, None
    except anthropic.AuthenticationError as e:
        return False, f"invalid ANTHROPIC_API_KEY: {e}"
    except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
        return True, f"anthropic_unreachable: {e}"
    except Exception as e:
        # Permission errors, unsupported model, etc. We log but don't
        # refuse to boot — the caller will see the real error on its
        # first request and can diagnose from there.
        return True, f"anthropic_unexpected: {e}"
