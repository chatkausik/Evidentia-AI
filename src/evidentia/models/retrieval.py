"""Retrieval contracts (design doc §10, §11).

`RankedEvidence` is deliberately fat: carrying every intermediate rank and score is what
makes retrieval auditable, powers the §24 ablation table, and lets the Research Studio's
retrieval debugger show *why* a chunk surfaced.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryIntent(StrEnum):
    DEFINITION = "definition"
    COMPARISON = "comparison"
    BENCHMARK = "benchmark"
    METHODOLOGY = "methodology"
    EVIDENCE = "evidence"
    MULTI_HOP = "multi_hop"
    EXPLORATORY = "exploratory"


class QueryClassification(BaseModel):
    """Pre-retrieval query analysis (§10).

    `keyword_specificity` and `semantic_complexity` shift the dense/lexical balance:
    "Results for Agentic RAG on HotpotQA 2025" is lexical, "What approaches improve
    retrieval reasoning?" is semantic.
    """

    intent: QueryIntent = QueryIntent.EXPLORATORY

    keyword_specificity: float = Field(ge=0, le=1, default=0.5)
    semantic_complexity: float = Field(ge=0, le=1, default=0.5)

    requires_multi_hop: bool = False

    preferred_sections: list[str] = Field(default_factory=list)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)

    @property
    def lexical_weight(self) -> float:
        """Share of fusion weight given to the lexical leg, in [0.2, 0.8]."""
        raw = 0.5 + (self.keyword_specificity - self.semantic_complexity) * 0.5
        return max(0.2, min(0.8, raw))

    @property
    def dense_weight(self) -> float:
        return 1.0 - self.lexical_weight


class RankedEvidence(BaseModel):
    """One retrieval candidate with its full provenance (§11)."""

    chunk_id: str
    document_id: str | None = None

    text: str = ""
    title: str | None = None
    section: str | None = None
    subsection: str | None = None
    page_number: int | None = None
    source_uri: str | None = None
    parent_chunk_id: str | None = None

    # --- the audit trail ---
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_rank: int = 0

    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def retrieved_by(self) -> Literal["dense", "sparse", "both"]:
        if self.dense_rank is not None and self.sparse_rank is not None:
            return "both"
        return "dense" if self.dense_rank is not None else "sparse"

    @property
    def score(self) -> float:
        """The score that decided the final ordering."""
        return self.rerank_score if self.rerank_score is not None else self.rrf_score


class RetrievalDebug(BaseModel):
    """Everything the retrieval debugger view needs for one query (§31)."""

    query: str
    namespace: str
    classification: QueryClassification | None = None
    metadata_filter: dict[str, Any] = Field(default_factory=dict)

    dense_candidates: int = 0
    sparse_candidates: int = 0
    fused_candidates: int = 0
    reranked_candidates: int = 0

    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0

    reranker_used: bool = False
    notes: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """The hybrid retriever's return value."""

    query: str
    namespace: str
    evidence: list[RankedEvidence] = Field(default_factory=list)
    debug: RetrievalDebug | None = None

    @property
    def chunk_ids(self) -> list[str]:
        return [item.chunk_id for item in self.evidence]
