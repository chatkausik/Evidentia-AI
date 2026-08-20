from __future__ import annotations

from typing import Any

import pytest

from evidentia.models.retrieval import RankedEvidence
from evidentia.retrieval.reranker import NoOpReranker, Reranker, build_reranker

CANDIDATES = [
    RankedEvidence(chunk_id="a", text="alpha", rrf_score=0.03, final_rank=1),
    RankedEvidence(chunk_id="b", text="beta", rrf_score=0.02, final_rank=2),
    RankedEvidence(chunk_id="c", text="gamma", rrf_score=0.01, final_rank=3),
]


async def test_noop_preserves_fusion_order() -> None:
    result = await NoOpReranker().rerank("q", CANDIDATES, top_k=3)
    assert [item.chunk_id for item in result] == ["a", "b", "c"]


async def test_noop_respects_top_k_and_renumbers() -> None:
    result = await NoOpReranker().rerank("q", CANDIDATES, top_k=2)
    assert [(item.chunk_id, item.final_rank) for item in result] == [("a", 1), ("b", 2)]


async def test_noop_does_not_fabricate_a_rerank_score() -> None:
    """An invented score would make an unranked run look reranked in the ablation table."""
    result = await NoOpReranker().rerank("q", CANDIDATES, top_k=3)
    assert all(item.rerank_score is None for item in result)


async def test_noop_handles_empty_input() -> None:
    assert await NoOpReranker().rerank("q", [], top_k=5) == []


def test_build_returns_noop_when_disabled(make_settings: Any) -> None:
    reranker = build_reranker(make_settings(rerank_backend="none"))
    assert isinstance(reranker, NoOpReranker)
    assert isinstance(reranker, Reranker)
    assert reranker.model == "none"


def test_cohere_backend_requires_a_key(make_settings: Any) -> None:
    with pytest.raises(ValueError, match="requires COHERE_API_KEY"):
        make_settings(rerank_backend="cohere")


def test_build_returns_cohere_when_configured(make_settings: Any) -> None:
    from evidentia.retrieval.reranker import CohereReranker

    reranker = build_reranker(make_settings(rerank_backend="cohere", cohere_api_key="co-test"))
    assert isinstance(reranker, CohereReranker)
    assert isinstance(reranker, Reranker)
    assert reranker.model == "rerank-v3.5"
