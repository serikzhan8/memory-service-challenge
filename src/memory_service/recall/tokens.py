"""Token estimation. Approximate is fine — the spec accepts up to ~2x slop."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _enc():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        return len(_enc().encode(text))
    except Exception:
        # Worst case: fall back to a rough char/4 heuristic. Never crash recall
        # over a token-counting issue.
        return max(1, len(text) // 4)
