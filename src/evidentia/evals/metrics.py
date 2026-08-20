"""Retrieval metrics (design doc §21).

Pure functions over ranked id lists — no I/O, no config — so they can be unit-tested
against hand-computed values, which is the only way to trust an evaluation suite.

All metrics use binary relevance: a chunk is relevant or it is not.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant items that appear in the top k.

    Undefined when nothing is relevant; returns 0.0 so a mislabelled question cannot
    silently inflate the average.
    """
    if not relevant:
        return 0.0
    found = len(set(retrieved[:k]) & relevant)
    return found / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the top k that is relevant. Divides by k, not by the result count."""
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def first_relevant_rank(retrieved: Sequence[str], relevant: set[str]) -> int | None:
    for rank, identifier in enumerate(retrieved, start=1):
        if identifier in relevant:
            return rank
    return None


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant hit; 0 when there is none."""
    rank = first_relevant_rank(retrieved, relevant)
    return 1.0 / rank if rank is not None else 0.0


def dcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Discounted cumulative gain with binary gains and log2(rank + 1) discounting."""
    return sum(
        1.0 / math.log2(rank + 1)
        for rank, identifier in enumerate(retrieved[:k], start=1)
        if identifier in relevant
    )


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """DCG normalized by the best achievable ordering."""
    if not relevant:
        return 0.0
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    if ideal == 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal


def hit_rate(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 when at least one relevant item is in the top k."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile; `fraction` in [0, 1]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
