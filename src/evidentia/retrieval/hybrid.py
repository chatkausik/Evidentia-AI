"""The two-stage hybrid retrieval engine (design doc §9, §11).

                 Query
                   │
           ┌───────┴────────┐
           ▼                ▼
      Dense (top 30)   Lexical (top 30)
           └───────┬────────┘
                   ▼
          Deduplicate by chunk id
                   ▼
        Reciprocal Rank Fusion  (top 30)
                   ▼
          Cross-encoder rerank  (top 8)

Two independent retrievers rather than one combined index: it costs a little more
operationally but makes each leg separately measurable, which is what the §24 ablation
ladder needs.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from evidentia.config import Settings, get_settings
from evidentia.models.retrieval import (
    QueryClassification,
    RankedEvidence,
    RetrievalDebug,
    RetrievalResult,
)
from evidentia.observability import get_logger
from evidentia.retrieval.classifier import QueryClassifier, classify_heuristically
from evidentia.retrieval.dense import DenseRetriever
from evidentia.retrieval.fusion import reciprocal_rank_fusion
from evidentia.retrieval.reranker import NoOpReranker, Reranker
from evidentia.retrieval.sparse import SparseRetriever

logger = get_logger(__name__)


def _merge(dense: list[RankedEvidence], sparse: list[RankedEvidence]) -> dict[str, RankedEvidence]:
    """Deduplicate by chunk id, preserving both legs' ranks on the surviving record."""
    merged: dict[str, RankedEvidence] = {}
    for item in dense:
        merged[item.chunk_id] = item
    for item in sparse:
        existing = merged.get(item.chunk_id)
        if existing is None:
            merged[item.chunk_id] = item
            continue
        merged[item.chunk_id] = existing.model_copy(
            update={
                "sparse_rank": item.sparse_rank,
                "sparse_score": item.sparse_score,
                # The lexical leg reads text straight from SQLite, so prefer it when the
                # vector store did not carry the text in its metadata payload.
                "text": existing.text or item.text,
                "document_id": existing.document_id or item.document_id,
                "section": existing.section or item.section,
                "parent_chunk_id": existing.parent_chunk_id or item.parent_chunk_id,
            }
        )
    return merged


class HybridRetriever:
    """Orchestrates classification -> parallel retrieval -> fusion -> reranking."""

    def __init__(
        self,
        *,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        reranker: Reranker | None = None,
        classifier: QueryClassifier | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker or NoOpReranker()
        self.classifier = classifier or QueryClassifier(llm=None)

    async def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
        classification: QueryClassification | None = None,
        use_dense: bool = True,
        use_sparse: bool = True,
        use_fusion: bool = True,
        use_reranker: bool = True,
        use_classifier: bool = True,
        use_llm_classifier: bool = True,
        debug: bool = False,
    ) -> RetrievalResult:
        """Run the funnel.

        The `use_*` switches exist so the §24 ablation runner can disable one stage at a
        time through the same code path production uses, rather than a parallel
        implementation that could drift.

        `use_classifier=False` skips classification entirely (balanced fusion weights, no
        filters); `use_llm_classifier=False` keeps classification but makes it the
        deterministic heuristic.
        """
        namespace = namespace or self.settings.default_namespace
        top_k = top_k or self.settings.rerank_top_k
        started = time.perf_counter()
        notes: list[str] = []

        if not (use_dense or use_sparse):
            raise ValueError("at least one of use_dense / use_sparse must be enabled")

        # --- classify (§10) -------------------------------------------------------
        # Evaluation and ablation runs pin `use_llm_classifier=False`: an LLM in the
        # query path costs one model call per query and can vary (or refuse) between
        # runs, which breaks the §24 requirement that an ablation isolate one variable.
        if classification is None and use_classifier:
            classification = (
                await self.classifier.classify(query)
                if use_llm_classifier
                else classify_heuristically(query)
            )
        resolved = classification or QueryClassification()

        # Filters have two very different provenances. A caller-supplied filter is an
        # instruction and must be honoured exactly. A classifier-derived filter is a
        # guess about the query, and a wrong guess against a corpus that lacks the field
        # silently eliminates every candidate — so it is retried away below.
        inferred_filter: dict[str, Any] = dict(resolved.metadata_filters)
        explicit_filter: dict[str, Any] = dict(metadata_filter or {})
        combined_filter: dict[str, Any] = {**inferred_filter, **explicit_filter}
        sections = resolved.preferred_sections or None

        # --- retrieve both legs concurrently (§9) ---------------------------------
        dense_started = time.perf_counter()
        dense_task = (
            self.dense.search(
                query,
                namespace=namespace,
                top_k=self.settings.dense_top_k,
                metadata_filter=combined_filter or None,
            )
            if use_dense
            else _empty()
        )
        sparse_task = (
            self.sparse.search(
                query,
                namespace=namespace,
                top_k=self.settings.sparse_top_k,
                sections=sections,
            )
            if use_sparse
            else _empty()
        )
        dense_hits, sparse_hits = await asyncio.gather(dense_task, sparse_task)

        # An inferred filter that matched nothing is a bad guess, not a real result.
        if use_dense and not dense_hits and inferred_filter:
            logger.info(
                "retrieval_retry_without_inferred_filter",
                namespace=namespace,
                dropped=sorted(inferred_filter),
            )
            notes.append(
                f"inferred filter {sorted(inferred_filter)} matched nothing; retried without it"
            )
            combined_filter = explicit_filter
            dense_hits = await self.dense.search(
                query,
                namespace=namespace,
                top_k=self.settings.dense_top_k,
                metadata_filter=combined_filter or None,
            )
        retrieval_ms = (time.perf_counter() - dense_started) * 1000

        merged = _merge(dense_hits, sparse_hits)
        if not merged:
            return self._empty_result(query, namespace, resolved, combined_filter, debug, started)

        # --- fuse (§9) ------------------------------------------------------------
        if use_fusion and use_dense and use_sparse:
            fused = reciprocal_rank_fusion(
                [[item.chunk_id for item in dense_hits], [item.chunk_id for item in sparse_hits]],
                k=self.settings.rrf_k,
                weights=[resolved.dense_weight, resolved.lexical_weight],
            )
        else:
            # Single-leg (or fusion-disabled) run: rank by whichever leg produced results.
            source = dense_hits or sparse_hits
            fused = [
                (item.chunk_id, 1.0 / (self.settings.rrf_k + rank))
                for rank, item in enumerate(source, start=1)
            ]
            if use_dense and use_sparse:
                notes.append("fusion disabled; ranked by the dense leg only")

        candidates: list[RankedEvidence] = []
        for rank, (chunk_id, score) in enumerate(fused[: self.settings.fusion_top_k], start=1):
            item = merged.get(chunk_id)
            if item is None:
                continue
            candidates.append(item.model_copy(update={"rrf_score": score, "final_rank": rank}))

        # --- rerank (§11) ---------------------------------------------------------
        rerank_started = time.perf_counter()
        reranker_used = False
        if use_reranker and not isinstance(self.reranker, NoOpReranker):
            evidence = await self.reranker.rerank(query, candidates, top_k=top_k)
            reranker_used = True
        else:
            evidence = [
                item.model_copy(update={"final_rank": rank})
                for rank, item in enumerate(candidates[:top_k], start=1)
            ]
            if use_reranker:
                notes.append("reranking skipped: RERANK_BACKEND=none")
        rerank_ms = (time.perf_counter() - rerank_started) * 1000

        total_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "retrieval_complete",
            namespace=namespace,
            dense=len(dense_hits),
            sparse=len(sparse_hits),
            fused=len(candidates),
            returned=len(evidence),
            reranked=reranker_used,
            total_ms=round(total_ms, 1),
        )

        return RetrievalResult(
            query=query,
            namespace=namespace,
            evidence=evidence,
            debug=RetrievalDebug(
                query=query,
                namespace=namespace,
                classification=resolved,
                metadata_filter=combined_filter,
                dense_candidates=len(dense_hits),
                sparse_candidates=len(sparse_hits),
                fused_candidates=len(candidates),
                reranked_candidates=len(evidence),
                dense_ms=retrieval_ms,
                sparse_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                total_ms=total_ms,
                reranker_used=reranker_used,
                notes=notes,
            )
            if debug
            else None,
        )

    def _empty_result(
        self,
        query: str,
        namespace: str,
        classification: QueryClassification,
        metadata_filter: dict[str, Any],
        debug: bool,
        started: float,
    ) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            namespace=namespace,
            evidence=[],
            debug=RetrievalDebug(
                query=query,
                namespace=namespace,
                classification=classification,
                metadata_filter=metadata_filter,
                total_ms=(time.perf_counter() - started) * 1000,
                notes=["no candidates retrieved"],
            )
            if debug
            else None,
        )


async def _empty() -> list[RankedEvidence]:
    return []


def build_hybrid_retriever(
    *,
    dense: DenseRetriever,
    sparse: SparseRetriever,
    reranker: Reranker | None = None,
    classifier: QueryClassifier | None = None,
    settings: Settings | None = None,
) -> HybridRetriever:
    return HybridRetriever(
        dense=dense,
        sparse=sparse,
        reranker=reranker,
        classifier=classifier,
        settings=settings,
    )
