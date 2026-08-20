"""Document intake and corpus browsing (design doc §2, §25).

Intake returns immediately and indexes in a `BackgroundTask` — the in-process stand-in
for the queue + workers deferred to Phase 5 (§33). The response shape is the one §2
specifies, so swapping in a real queue later does not change the contract.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, UploadFile

from evidentia.api.deps import RuntimeDep
from evidentia.api.schemas import DocumentListResponse, DocumentSummary, IngestResponse
from evidentia.ingestion.pipeline import SUPPORTED_SUFFIXES
from evidentia.models.document import ChunkLevel
from evidentia.observability import get_logger
from evidentia.runtime import Runtime

logger = get_logger(__name__)

router = APIRouter(prefix="/v1/documents", tags=["documents"])


def _to_summary(row: dict[str, object]) -> DocumentSummary:
    return DocumentSummary(
        document_id=str(row["document_id"]),
        namespace=str(row["namespace"]),
        source_uri=str(row["source_uri"]),
        title=str(row["title"]),
        document_type=str(row["document_type"]),
        status=str(row["status"]),
        page_count=row["page_count"] if isinstance(row["page_count"], int) else None,
        chunking_version=str(row["chunking_version"]),
        embedding_model=str(row["embedding_model"]),
        embedding_version=str(row["embedding_version"]),
        created_at=str(row["created_at"]) if row.get("created_at") else None,
    )


async def _ingest(runtime: Runtime, data: bytes, name: str, namespace: str, force: bool) -> None:
    suffix = f".{name.rsplit('.', 1)[-1].lower()}" if "." in name else ".txt"
    try:
        await runtime.pipeline.ingest_bytes(
            data, source_uri=name, namespace=namespace, suffix=suffix, force=force
        )
    except Exception as error:
        logger.error("background_ingestion_failed", source=name, error=repr(error))


@router.post("", response_model=IngestResponse, status_code=202)
async def upload(
    runtime: RuntimeDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File(description="PDF, Markdown, HTML or text.")],
    namespace: Annotated[str | None, Query()] = None,
    force: Annotated[bool, Query(description="Re-index even if unchanged (§34).")] = False,
) -> IngestResponse:
    """Accept a document and index it asynchronously."""
    name = file.filename or "upload.txt"
    suffix = f".{name.rsplit('.', 1)[-1].lower()}" if "." in name else ""
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")

    target = namespace or runtime.settings.default_namespace
    background.add_task(_ingest, runtime, data, name, target, force)
    return IngestResponse(status="queued", detail=f"indexing '{name}' into '{target}'")


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    runtime: RuntimeDep,
    namespace: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    rows = await runtime.documents.list(namespace=namespace, limit=limit, offset=offset)
    if namespace is None:
        total_row = await runtime.database.fetch_one("SELECT COUNT(*) AS n FROM documents")
    else:
        total_row = await runtime.database.fetch_one(
            "SELECT COUNT(*) AS n FROM documents WHERE namespace = ?", (namespace,)
        )
    return DocumentListResponse(
        documents=[_to_summary(row) for row in rows],
        total=int(total_row["n"]) if total_row else 0,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}")
async def get_document(runtime: RuntimeDep, document_id: str) -> dict[str, object]:
    """One document with its parent-level chunks, for the §30 source viewer."""
    row = await runtime.documents.get(document_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no such document: {document_id}")

    chunks = await runtime.chunks.list_by_document(document_id, level=ChunkLevel.PARENT)
    return {
        "document": _to_summary(row).model_dump(),
        "metadata": row.get("metadata_json"),
        "chunks": [chunk.model_dump() for chunk in chunks],
    }


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    runtime: RuntimeDep,
    document_id: str,
    namespace: Annotated[str | None, Query()] = None,
) -> None:
    row = await runtime.documents.get(document_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no such document: {document_id}")
    await runtime.pipeline.delete_document(
        document_id, namespace=namespace or str(row["namespace"])
    )
