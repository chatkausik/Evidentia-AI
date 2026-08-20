"""End-to-end hybrid retrieval over a real ingested corpus."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest
import pytest_asyncio

from evidentia.ingestion.embeddings import HashingEmbedder
from evidentia.ingestion.pipeline import IngestionPipeline
from evidentia.models.retrieval import RankedEvidence
from evidentia.retrieval.classifier import QueryClassifier, classify_heuristically
from evidentia.retrieval.dense import DenseRetriever
from evidentia.retrieval.hybrid import HybridRetriever
from evidentia.retrieval.reranker import NoOpReranker
from evidentia.retrieval.sparse import SparseRetriever
from evidentia.storage.database import ChunkRepository, Database
from evidentia.storage.vectorstore import LocalStore

pytestmark = pytest.mark.integration

CORPUS = {
    "agentic.md": """# Agentic RAG for Multi-Hop QA

## Abstract

Agentic retrieval decomposes questions into sub-questions and searches each one.

## Results

On HotpotQA the hybrid system reached Recall@10 of 0.87 and NDCG@10 of 0.80.
Reranking lifted NDCG@10 further to 0.91 at the cost of added latency.
""",
    "dense.md": """# Dense Passage Retrieval Baselines

## Abstract

Dense retrieval encodes questions and passages into a shared vector space.

## Results

Dense retrieval alone reached Recall@10 of 0.78 on the same benchmark.
Lexical methods remain stronger for rare technical terminology.
""",
    "cooking.md": """# Sourdough Fermentation Notes

## Abstract

Long fermentation develops flavour in bread dough through bacterial activity.

## Results

A twelve hour bulk ferment produced the most consistent crumb structure.
""",
}


class StubReranker:
    """Deterministic stand-in for Cohere: scores by term overlap."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    @property
    def model(self) -> str:
        return "stub-reranker"

    async def rerank(
        self, query: str, candidates: Sequence[RankedEvidence], *, top_k: int
    ) -> list[RankedEvidence]:
        self.calls.append((query, len(candidates)))
        terms = set(query.lower().split())

        def overlap(item: RankedEvidence) -> float:
            words = set(item.text.lower().split())
            return len(terms & words) / (len(terms) or 1)

        ordered = sorted(candidates, key=overlap, reverse=True)[:top_k]
        return [
            item.model_copy(update={"rerank_score": overlap(item), "final_rank": rank})
            for rank, item in enumerate(ordered, start=1)
        ]


@pytest_asyncio.fixture
async def retriever(settings: Any) -> AsyncIterator[HybridRetriever]:
    async with Database(":memory:") as database:
        store = LocalStore(path=None)
        embedder = HashingEmbedder(dimensions=256)
        pipeline = IngestionPipeline(
            database=database,
            vector_store=store,
            embedder=embedder,
            llm=None,
            settings=settings,
        )
        for name, body in CORPUS.items():
            await pipeline.ingest_bytes(
                body.encode(), source_uri=name, namespace="ns", suffix=".md"
            )

        yield HybridRetriever(
            dense=DenseRetriever(vector_store=store, embedder=embedder),
            sparse=SparseRetriever(chunks=ChunkRepository(database)),
            reranker=NoOpReranker(),
            classifier=QueryClassifier(llm=None),
            settings=settings,
        )


async def test_hybrid_search_finds_the_relevant_document(retriever: HybridRetriever) -> None:
    result = await retriever.search("HotpotQA Recall@10 hybrid", namespace="ns", top_k=5)
    assert result.evidence
    assert "HotpotQA" in result.evidence[0].text


async def test_irrelevant_documents_rank_below_relevant_ones(
    retriever: HybridRetriever,
) -> None:
    result = await retriever.search("retrieval benchmark recall", namespace="ns", top_k=6)
    texts = [item.text.lower() for item in result.evidence]
    assert not texts[0].startswith("long fermentation")


async def test_results_are_ranked_and_numbered(retriever: HybridRetriever) -> None:
    result = await retriever.search("dense retrieval", namespace="ns", top_k=5)
    assert [item.final_rank for item in result.evidence] == list(range(1, len(result.evidence) + 1))


async def test_audit_trail_is_populated(retriever: HybridRetriever) -> None:
    """§11: every candidate carries the ranks that produced it."""
    result = await retriever.search("Recall@10 HotpotQA", namespace="ns", top_k=5)
    top = result.evidence[0]
    assert top.rrf_score > 0
    assert top.dense_rank is not None or top.sparse_rank is not None
    assert top.retrieved_by in {"dense", "sparse", "both"}


async def test_lexical_leg_catches_an_exact_technical_term(
    retriever: HybridRetriever,
) -> None:
    """The reason for a lexical leg at all (§9)."""
    result = await retriever.search(
        "HotpotQA", namespace="ns", top_k=5, use_dense=False, use_sparse=True
    )
    assert result.evidence
    assert any("HotpotQA" in item.text for item in result.evidence)
    assert all(item.sparse_rank is not None for item in result.evidence)


async def test_dense_only_run_returns_dense_ranks(retriever: HybridRetriever) -> None:
    result = await retriever.search(
        "fermentation flavour", namespace="ns", top_k=5, use_dense=True, use_sparse=False
    )
    assert result.evidence
    assert all(item.dense_rank is not None for item in result.evidence)


async def test_fusion_merges_both_legs(retriever: HybridRetriever) -> None:
    result = await retriever.search("hybrid retrieval Recall@10", namespace="ns", top_k=8)
    assert any(item.retrieved_by == "both" for item in result.evidence)


async def test_disabling_both_legs_is_rejected(retriever: HybridRetriever) -> None:
    with pytest.raises(ValueError, match="at least one of use_dense"):
        await retriever.search("x", namespace="ns", use_dense=False, use_sparse=False)


async def test_namespace_isolation(retriever: HybridRetriever) -> None:
    result = await retriever.search("HotpotQA", namespace="other", top_k=5)
    assert result.evidence == []


async def test_top_k_is_respected(retriever: HybridRetriever) -> None:
    result = await retriever.search("retrieval", namespace="ns", top_k=2)
    assert len(result.evidence) <= 2


async def test_debug_payload_describes_the_funnel(retriever: HybridRetriever) -> None:
    result = await retriever.search("Recall@10 HotpotQA", namespace="ns", top_k=5, debug=True)
    debug = result.debug
    assert debug is not None
    assert debug.dense_candidates > 0
    assert debug.sparse_candidates > 0
    assert debug.fused_candidates >= debug.reranked_candidates
    assert debug.classification is not None
    assert debug.reranker_used is False
    assert "reranking skipped: RERANK_BACKEND=none" in debug.notes
    assert debug.total_ms >= 0


async def test_reranker_reorders_and_scores(retriever: HybridRetriever) -> None:
    stub = StubReranker()
    retriever.reranker = stub
    result = await retriever.search("HotpotQA Recall hybrid", namespace="ns", top_k=3, debug=True)

    assert stub.calls, "the reranker was never invoked"
    assert result.debug is not None and result.debug.reranker_used is True
    assert all(item.rerank_score is not None for item in result.evidence)
    scores = [item.rerank_score for item in result.evidence]
    assert scores == sorted(scores, reverse=True)


async def test_reranker_can_be_bypassed_for_ablation(retriever: HybridRetriever) -> None:
    retriever.reranker = StubReranker()
    result = await retriever.search(
        "HotpotQA", namespace="ns", top_k=3, use_reranker=False, debug=True
    )
    assert result.debug is not None and result.debug.reranker_used is False
    assert all(item.rerank_score is None for item in result.evidence)


async def test_metadata_filter_narrows_results(retriever: HybridRetriever) -> None:
    """A filter matching nothing must not silently return unfiltered results."""
    result = await retriever.search(
        "retrieval",
        namespace="ns",
        top_k=5,
        metadata_filter={"publication_year": {"$gte": 3000}},
        use_sparse=False,
    )
    assert result.evidence == []


async def test_section_preference_is_applied(retriever: HybridRetriever) -> None:
    classification = classify_heuristically("What were the results on the benchmark?")
    assert "results" in classification.preferred_sections
    result = await retriever.search(
        "results benchmark",
        namespace="ns",
        top_k=5,
        classification=classification,
        use_dense=False,
    )
    assert all(item.section is None or "result" in item.section.lower() for item in result.evidence)


async def test_empty_corpus_query_is_graceful(settings: Any) -> None:
    async with Database(":memory:") as database:
        retriever = HybridRetriever(
            dense=DenseRetriever(
                vector_store=LocalStore(path=None), embedder=HashingEmbedder(dimensions=256)
            ),
            sparse=SparseRetriever(chunks=ChunkRepository(database)),
            settings=settings,
        )
        result = await retriever.search("anything", namespace="empty", top_k=5, debug=True)
        assert result.evidence == []
        assert result.debug is not None
        assert "no candidates retrieved" in result.debug.notes


async def test_inferred_filter_that_matches_nothing_is_retried_away(
    retriever: HybridRetriever,
) -> None:
    """A classifier guess must not be able to zero out retrieval.

    Regression: a heuristic `publication_year` filter against a corpus with no year
    metadata silently eliminated every dense candidate.
    """
    from evidentia.models.retrieval import QueryClassification

    classification = QueryClassification(metadata_filters={"publication_year": {"$gte": 3000}})
    result = await retriever.search(
        "hybrid retrieval recall",
        namespace="ns",
        top_k=5,
        classification=classification,
        use_sparse=False,
        debug=True,
    )
    assert result.evidence, "inferred filter eliminated every candidate"
    assert result.debug is not None
    assert any("matched nothing; retried without it" in note for note in result.debug.notes)


async def test_explicit_filter_is_still_honoured(retriever: HybridRetriever) -> None:
    """A caller-supplied filter is an instruction, not a guess — it must be respected."""
    result = await retriever.search(
        "retrieval",
        namespace="ns",
        top_k=5,
        metadata_filter={"publication_year": {"$gte": 3000}},
        use_sparse=False,
    )
    assert result.evidence == []
