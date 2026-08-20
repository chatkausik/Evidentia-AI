"""Reciprocal Rank Fusion (design doc §9).

    RRF(d) = Σ_i  weight_i / (k + rank_i(d))

RRF is rank-based rather than score-based, which is exactly why it works here: the dense
retriever returns cosine similarities and the lexical retriever returns BM25 scores, and
those are not comparable on any common scale. Fusing positions sidesteps the problem
entirely — no score normalization, no tuning per corpus.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

DEFAULT_K = 60


def reciprocal_rank_fusion(
    result_sets: Sequence[Sequence[str]],
    *,
    k: int = DEFAULT_K,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists into one ranking, best first.

    `result_sets` are ordered best-first. `weights` defaults to 1.0 per set; the
    query classifier (§10) supplies uneven weights to favour the lexical or dense leg.
    """
    if weights is None:
        weights = [1.0] * len(result_sets)
    if len(weights) != len(result_sets):
        raise ValueError(
            f"weights has {len(weights)} entries but there are {len(result_sets)} result sets"
        )
    if k <= 0:
        raise ValueError("RRF k must be positive")

    scores: dict[str, float] = {}
    # Ties are broken by best rank achieved in any list, then by id, so fusion is
    # deterministic across runs — ablations depend on that.
    best_rank: dict[str, int] = {}

    for results, weight in zip(result_sets, weights, strict=True):
        for rank, identifier in enumerate(results, start=1):
            scores[identifier] = scores.get(identifier, 0.0) + weight / (k + rank)
            best_rank[identifier] = min(best_rank.get(identifier, rank), rank)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0]),
    )


def rank_positions(results: Sequence[str]) -> Mapping[str, int]:
    """Map each id to its 1-based rank, for populating `dense_rank` / `sparse_rank`."""
    return {identifier: rank for rank, identifier in enumerate(results, start=1)}
