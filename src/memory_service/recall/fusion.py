"""Reciprocal Rank Fusion across retrieval strategies.

  score(d) = Σᵢ 1 / (k + rankᵢ(d))

where rank is 1-indexed and k=60 is the standard RRF constant.

RRF earns its keep because it's parameter-free and robust against the
score-scale differences between embedding cosine, ts_rank, confidence,
etc. — a problem that weighted-score normalization handles poorly.

Inputs are lists of `(Memory, score)` from each strategy. The local
score is used only as a tiebreaker for strategy-internal ordering;
fusion uses ranks.
"""

from __future__ import annotations

from collections import defaultdict
from uuid import UUID

from memory_service.storage.models import Memory


def reciprocal_rank_fusion(
    *strategy_results: list[tuple[Memory, float]],
    k: int = 60,
) -> list[tuple[Memory, float]]:
    """Fuse multiple ranked lists into one. Returns descending RRF score."""
    rrf_score: dict[UUID, float] = defaultdict(float)
    seen: dict[UUID, Memory] = {}

    for ranked in strategy_results:
        # Sort each strategy's list by its local score, descending, so
        # rank 1 is the strategy's top hit.
        ranked_sorted = sorted(ranked, key=lambda pair: pair[1], reverse=True)
        for rank, (memory, _local_score) in enumerate(ranked_sorted, start=1):
            seen[memory.id] = memory
            rrf_score[memory.id] += 1.0 / (k + rank)

    fused = [(seen[mid], score) for mid, score in rrf_score.items()]
    fused.sort(key=lambda pair: pair[1], reverse=True)
    return fused
