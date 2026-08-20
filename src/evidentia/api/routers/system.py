"""Health and readiness (design doc §25)."""

from __future__ import annotations

from fastapi import APIRouter

from evidentia import __version__
from evidentia.api.deps import RuntimeDep
from evidentia.api.schemas import HealthResponse, NamespaceSummary, ReadyResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness — deliberately does no I/O."""
    return HealthResponse(version=__version__)


@router.get("/ready", response_model=ReadyResponse)
async def ready(runtime: RuntimeDep) -> ReadyResponse:
    """Readiness, including which backends are actually wired up."""
    settings = runtime.settings
    documents = await runtime.database.fetch_one("SELECT COUNT(*) AS n FROM documents")
    chunks = await runtime.database.fetch_one("SELECT COUNT(*) AS n FROM chunks")

    notes: list[str] = []
    if runtime.llm is None:
        notes.append(
            "ANTHROPIC_API_KEY unset: metadata extraction and query classification "
            "fall back to heuristics"
        )
    if settings.rerank_backend == "none":
        notes.append("RERANK_BACKEND=none: results are fusion-ordered, not reranked (§11)")
    if settings.embedding_backend == "hashing":
        notes.append("EMBEDDING_BACKEND=hashing: offline embedder, do not report its metrics")

    document_count = int(documents["n"]) if documents else 0
    return ReadyResponse(
        status="ready" if document_count > 0 else "degraded",
        vector_backend=settings.vector_backend,
        embedding_backend=settings.embedding_backend,
        rerank_backend=settings.rerank_backend,
        llm_available=runtime.llm is not None,
        documents=document_count,
        chunks=int(chunks["n"]) if chunks else 0,
        notes=notes,
    )


@router.get("/v1/namespaces", response_model=list[NamespaceSummary], tags=["documents"])
async def namespaces(runtime: RuntimeDep) -> list[NamespaceSummary]:
    """Corpora available to query. Namespaces are the tenancy boundary (§8)."""
    rows = await runtime.database.fetch_all(
        """
        SELECT d.namespace AS namespace,
               COUNT(DISTINCT d.document_id) AS documents,
               (SELECT COUNT(*) FROM chunks c WHERE c.namespace = d.namespace) AS chunks
        FROM documents d
        GROUP BY d.namespace
        ORDER BY documents DESC
        """
    )
    return [
        NamespaceSummary(
            namespace=str(row["namespace"]),
            documents=int(row["documents"]),
            chunks=int(row["chunks"]),
        )
        for row in rows
    ]
