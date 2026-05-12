"""In-process metrics.

Tiny custom implementation rather than Prometheus / OTel because the
`/metrics` endpoint here exists for one consumer — the eval reviewer who
hits it once during inspection. We don't need a scrape format, push
gateway, or histogram cardinality control.

Public API:
  incr(name, by=1)           — increment a named counter
  observe(name, value)       — record a sample for a named histogram
  snapshot() -> dict         — current state as plain JSON

Counters are unbounded; histograms keep the last N samples (rolling
window) and compute p50/p95 lazily. Single-process, asyncio-only — no
locks needed because Python's GIL serialises the small critical sections.
"""

from __future__ import annotations

from collections import defaultdict, deque
from statistics import median
from typing import Any

# Counters: unbounded.
_counters: dict[str, int] = defaultdict(int)

# Histograms: rolling window of the last N samples per name. Bounded so
# memory doesn't grow with traffic; 1024 is enough for stable p50/p95
# under any reasonable per-request load.
_HISTOGRAM_WINDOW = 1024
_histograms: dict[str, deque[float]] = defaultdict(
    lambda: deque(maxlen=_HISTOGRAM_WINDOW)
)


def incr(name: str, by: int = 1) -> None:
    _counters[name] += by


def observe(name: str, value: float) -> None:
    _histograms[name].append(float(value))


def _percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    samples = sorted(samples)
    k = max(0, min(len(samples) - 1, int(round(p * (len(samples) - 1)))))
    return samples[k]


def snapshot() -> dict[str, Any]:
    """Return current metrics as a plain dict suitable for JSON serialisation."""
    histos: dict[str, dict[str, float | int]] = {}
    for name, samples_dq in _histograms.items():
        samples = list(samples_dq)
        if not samples:
            continue
        histos[name] = {
            "count": len(samples),
            "p50": round(median(samples), 4),
            "p95": round(_percentile(samples, 0.95), 4),
            "min": round(min(samples), 4),
            "max": round(max(samples), 4),
        }
    return {
        "counters": dict(_counters),
        "histograms": histos,
    }


def reset() -> None:
    """Clear all metrics. Used by tests; not exposed via the API."""
    _counters.clear()
    _histograms.clear()
