"""API request/response contracts (design doc §25, §26).

These wrap the internal Pydantic models rather than re-declaring them, so the OpenAPI
schema the frontend generates types from stays in step with the domain contracts.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from evidentia.models.retrieval import RankedEvidence, RetrievalDebug


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded"]
    vector_backend: str
    embedding_backend: str
    rerank_backend: str
    llm_available: bool
    documents: int
    chunks: int
    notes: list[str] = Field(default_factory=list)


class NamespaceSummary(BaseModel):
    namespace: str
    documents: int
    chunks: int


class DocumentSummary(BaseModel):
    document_id: str
    namespace: str
    source_uri: str
    title: str
    document_type: str
    status: str
    page_count: int | None = None
    chunking_version: str
    embedding_model: str
    embedding_version: str
    created_at: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int
    limit: int
    offset: int


class IngestResponse(BaseModel):
    """§2: intake returns immediately; indexing continues in the background."""

    document_id: str | None = None
    status: Literal["queued", "indexed", "skipped", "failed"]
    detail: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    namespace: str | None = None
    top_k: int = Field(default=8, ge=1, le=100)
    metadata_filter: dict[str, Any] | None = None
    use_dense: bool = True
    use_sparse: bool = True
    use_fusion: bool = True
    use_reranker: bool = True
    #: Off by default: a model call per query is slow and costs money (see CLAUDE.md).
    use_llm_classifier: bool = False


class SearchResponse(BaseModel):
    query: str
    namespace: str
    evidence: list[RankedEvidence]
    debug: RetrievalDebug | None = None


class ExperimentMetrics(BaseModel):
    experiment: str
    eval_run_id: str
    suite: str
    created_at: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class ExperimentListResponse(BaseModel):
    experiments: list[ExperimentMetrics]


class ResearchRequest(BaseModel):
    """§26. Accepted now so the contract is stable; the engine arrives in M2."""

    question: str = Field(min_length=1)
    namespace: str | None = None
    depth: Literal["quick", "standard", "deep"] = "standard"
    date_from: str | None = None
    date_to: str | None = None
    allowed_sources: list[str] | None = None
