"""The ingestion pipeline (design doc §33, §34, §35).

    bytes -> blob store -> parse -> chunk -> extract metadata -> embed -> vector upsert

Phase 5 moves the stages behind a queue with dedicated workers; here they run in-process
(and behind a FastAPI `BackgroundTask` in M5), which keeps the same ordering and the
same idempotency semantics.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evidentia.config import Settings, get_settings
from evidentia.ingestion.chunker import assert_no_atomic_splits, chunk_document
from evidentia.ingestion.embeddings import Embedder
from evidentia.ingestion.metadata import (
    extract_metadata,
    heuristic_metadata,
    metadata_for_vectors,
)
from evidentia.ingestion.parser import content_hash, derive_document_id, parse_document
from evidentia.llm import StructuredLLM
from evidentia.models.document import (
    Chunk,
    ChunkLevel,
    ChunkRecord,
    DocumentType,
    PaperMetadata,
    ParsedDocument,
)
from evidentia.observability import get_logger
from evidentia.storage.blobs import BlobStore
from evidentia.storage.database import ChunkRepository, Database, DocumentRepository
from evidentia.storage.vectorstore import VectorRecord, VectorStore

logger = get_logger(__name__)

#: Suffixes the parser understands; anything else is rejected up front.
SUPPORTED_SUFFIXES = frozenset({".pdf", ".md", ".markdown", ".html", ".htm", ".txt", ".text"})


@dataclass(slots=True)
class SourceDocument:
    """One item of a bulk ingestion request."""

    data: bytes
    source_uri: str
    suffix: str | None = None
    document_type: DocumentType | None = None


@dataclass(slots=True)
class IngestionResult:
    document_id: str
    status: str
    chunks_written: int = 0
    vectors_written: int = 0
    skipped: bool = False
    reason: str | None = None
    metadata: PaperMetadata | None = None
    warnings: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Coordinates the ingestion stages for one namespace."""

    def __init__(
        self,
        *,
        database: Database,
        vector_store: VectorStore,
        embedder: Embedder,
        blob_store: BlobStore | None = None,
        llm: StructuredLLM | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = database
        self.documents = DocumentRepository(database)
        self.chunks = ChunkRepository(database)
        self.vectors = vector_store
        self.embedder = embedder
        self.blobs = blob_store
        self.llm = llm

    async def ingest_bytes(
        self,
        data: bytes,
        *,
        source_uri: str,
        namespace: str | None = None,
        document_type: DocumentType | None = None,
        suffix: str | None = None,
        force: bool = False,
    ) -> IngestionResult:
        namespace = namespace or self.settings.default_namespace
        digest = content_hash(data)
        embedding_model = self.settings.active_embedding_model

        # --- §34 idempotency: identical bytes under identical versions is a no-op ---
        existing = await self.documents.find_identical(
            namespace=namespace,
            content_hash=digest,
            chunking_version=self.settings.chunking_version,
            embedding_model=embedding_model,
            embedding_version=self.settings.embedding_version,
        )
        if existing is not None and not force:
            logger.info("ingestion_skipped_duplicate", document_id=existing, source=source_uri)
            return IngestionResult(
                document_id=existing,
                status="indexed",
                skipped=True,
                reason="identical content_hash, chunking_version and embedding model (§34)",
            )

        # `force` re-indexes the *existing* document. Minting a fresh id would collide on
        # the identity index and leave two rows for the same bytes.
        document = parse_document(
            data,
            source_uri=source_uri,
            document_id=existing or derive_document_id(digest, namespace=namespace),
            document_type=document_type,
            suffix=suffix,
        )
        blob_uri = None
        if self.blobs is not None:
            blob_uri = self.blobs.put(data, content_hash=digest, suffix=suffix or "")

        await self.documents.upsert(
            document,
            namespace=namespace,
            chunking_version=self.settings.chunking_version,
            embedding_model=embedding_model,
            embedding_version=self.settings.embedding_version,
            status="parsing",
            blob_uri=blob_uri,
        )

        try:
            return await self._index(document, namespace=namespace, force=force)
        except Exception as error:
            await self.documents.set_status(document.document_id, "failed", repr(error))
            logger.error("ingestion_failed", document_id=document.document_id, error=repr(error))
            raise

    async def _index(
        self, document: ParsedDocument, *, namespace: str, force: bool
    ) -> IngestionResult:
        warnings: list[str] = []

        # --- chunk (§6) -----------------------------------------------------------
        chunks = chunk_document(document, settings=self.settings)
        assert_no_atomic_splits(document, chunks)

        if force:
            await self._purge_document(document.document_id, namespace=namespace)

        chunks_written = await self.chunks.insert_many(chunks, namespace=namespace)

        # --- metadata (§7) --------------------------------------------------------
        await self.documents.set_status(document.document_id, "extracting")
        metadata = await extract_metadata(document, llm=self.llm)
        if metadata.extraction_confidence == 0.0 and self.llm is not None:
            warnings.append("metadata extraction fell back to heuristics")
        await self.documents.set_metadata(document.document_id, metadata.model_dump(mode="json"))

        # --- embed + upsert (§8, §35) ---------------------------------------------
        await self.documents.set_status(document.document_id, "embedding")
        retrieval_chunks = [chunk for chunk in chunks if chunk.level is ChunkLevel.RETRIEVAL]
        vectors_written = await self._embed_and_upsert(
            retrieval_chunks,
            document=document,
            metadata=metadata,
            namespace=namespace,
        )

        await self.documents.set_status(document.document_id, "indexed")
        logger.info(
            "ingestion_complete",
            document_id=document.document_id,
            namespace=namespace,
            chunks=chunks_written,
            vectors=vectors_written,
            document_type=str(document.document_type),
        )
        return IngestionResult(
            document_id=document.document_id,
            status="indexed",
            chunks_written=chunks_written,
            vectors_written=vectors_written,
            metadata=metadata,
            warnings=warnings,
        )

    async def _purge_document(self, document_id: str, *, namespace: str) -> None:
        """Drop a document's previous generation so stale chunks cannot survive a re-index."""
        async with self.chunks.db.transaction() as connection:
            await connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        await self.vectors.delete_document(document_id, namespace=namespace)

    async def _embed_and_upsert(
        self,
        chunks: list[Chunk],
        *,
        document: ParsedDocument,
        metadata: PaperMetadata,
        namespace: str,
    ) -> int:
        if not chunks:
            return 0

        await self.vectors.ensure_ready(self.embedder.dimensions)
        vectors = await self.embedder.embed_documents([chunk.text for chunk in chunks])

        records = [
            VectorRecord(
                chunk_id=chunk.chunk_id,
                values=values,
                metadata=self._vector_metadata(chunk, document=document, metadata=metadata),
            )
            for chunk, values in zip(chunks, vectors, strict=True)
        ]
        return await self.vectors.upsert(records, namespace=namespace)

    def _vector_metadata(
        self, chunk: Chunk, *, document: ParsedDocument, metadata: PaperMetadata
    ) -> dict[str, Any]:
        """Build the Pinecone metadata payload denormalized onto a chunk's vector (§8)."""
        record = ChunkRecord(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            parent_chunk_id=chunk.parent_chunk_id,
            title=metadata.title or document.title,
            section=chunk.section,
            subsection=chunk.subsection,
            chunk_type=chunk.level,
            publication_year=metadata.publication_year,
            authors=metadata.authors,
            topics=metadata.topics,
            datasets=metadata.datasets,
            methods=metadata.methods,
            text=chunk.text,
            token_count=chunk.token_count,
            source_uri=document.source_uri,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            embedding_model=self.embedder.model,
            embedding_version=self.settings.embedding_version,
            chunking_version=self.settings.chunking_version,
        )
        payload = record.vector_metadata()
        payload.update(metadata_for_vectors(metadata))
        return payload

    async def ingest_batch(
        self,
        items: Sequence[SourceDocument],
        *,
        namespace: str | None = None,
        force: bool = False,
        extract_document_metadata: bool = True,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[IngestionResult]:
        """Ingest many documents with batched embedding (§47).

        The per-document path issues one embedding request and one vector upsert per
        document, which is fine for a handful of files and quadratic for a corpus: the
        local vector store rewrites its whole matrix on every upsert. This path parses
        and chunks everything first, embeds across document boundaries in provider-sized
        batches, then upserts once.

        `extract_document_metadata=False` skips the §7 extraction agent — one LLM call
        per document is the wrong trade for a benchmark corpus that is never filtered on
        metadata.
        """
        namespace = namespace or self.settings.default_namespace
        embedding_model = self.settings.active_embedding_model

        results: list[IngestionResult] = []
        pending: list[tuple[ParsedDocument, PaperMetadata, list[Chunk], IngestionResult]] = []

        for index, item in enumerate(items):
            digest = content_hash(item.data)
            existing = await self.documents.find_identical(
                namespace=namespace,
                content_hash=digest,
                chunking_version=self.settings.chunking_version,
                embedding_model=embedding_model,
                embedding_version=self.settings.embedding_version,
            )
            if existing is not None and not force:
                results.append(
                    IngestionResult(
                        document_id=existing,
                        status="indexed",
                        skipped=True,
                        reason="identical content_hash and versions (§34)",
                    )
                )
                continue

            document = parse_document(
                item.data,
                source_uri=item.source_uri,
                document_id=existing or derive_document_id(digest, namespace=namespace),
                document_type=item.document_type,
                suffix=item.suffix,
            )
            blob_uri = None
            if self.blobs is not None:
                blob_uri = self.blobs.put(item.data, content_hash=digest, suffix=item.suffix or "")

            await self.documents.upsert(
                document,
                namespace=namespace,
                chunking_version=self.settings.chunking_version,
                embedding_model=embedding_model,
                embedding_version=self.settings.embedding_version,
                status="embedding",
                blob_uri=blob_uri,
            )

            chunks = chunk_document(document, settings=self.settings)
            assert_no_atomic_splits(document, chunks)
            if force and existing is not None:
                await self._purge_document(document.document_id, namespace=namespace)
            written = await self.chunks.insert_many(chunks, namespace=namespace)

            metadata = (
                await extract_metadata(document, llm=self.llm)
                if extract_document_metadata
                else heuristic_metadata(document)
            )
            await self.documents.set_metadata(
                document.document_id, metadata.model_dump(mode="json")
            )

            result = IngestionResult(
                document_id=document.document_id,
                status="embedding",
                chunks_written=written,
                metadata=metadata,
            )
            results.append(result)
            pending.append(
                (
                    document,
                    metadata,
                    [chunk for chunk in chunks if chunk.level is ChunkLevel.RETRIEVAL],
                    result,
                )
            )
            if progress is not None:
                progress(index + 1, len(items))

        if pending:
            await self._embed_and_upsert_batch(pending, namespace=namespace)

        for _, _, _, result in pending:
            await self.documents.set_status(result.document_id, "indexed")
            result.status = "indexed"

        logger.info(
            "batch_ingestion_complete",
            namespace=namespace,
            documents=len(results),
            indexed=len(pending),
            skipped=sum(1 for result in results if result.skipped),
        )
        return results

    async def _embed_and_upsert_batch(
        self,
        pending: Sequence[tuple[ParsedDocument, PaperMetadata, list[Chunk], IngestionResult]],
        *,
        namespace: str,
    ) -> None:
        """Embed every pending chunk in provider-sized batches, then upsert once."""
        flat: list[tuple[ParsedDocument, PaperMetadata, Chunk, IngestionResult]] = [
            (document, metadata, chunk, result)
            for document, metadata, chunks, result in pending
            for chunk in chunks
        ]
        if not flat:
            return

        await self.vectors.ensure_ready(self.embedder.dimensions)
        vectors = await self.embedder.embed_documents([entry[2].text for entry in flat])

        records: list[VectorRecord] = []
        for (document, metadata, chunk, result), values in zip(flat, vectors, strict=True):
            records.append(
                VectorRecord(
                    chunk_id=chunk.chunk_id,
                    values=values,
                    metadata=self._vector_metadata(chunk, document=document, metadata=metadata),
                )
            )
            result.vectors_written += 1

        await self.vectors.upsert(records, namespace=namespace)

    async def ingest_path(
        self,
        path: Path,
        *,
        namespace: str | None = None,
        document_type: DocumentType | None = None,
        force: bool = False,
    ) -> IngestionResult:
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise ValueError(f"Unsupported file type '{suffix}'. Supported: {supported}")
        # Blocking I/O off the event loop: M5 serves ingestion from a FastAPI worker.
        data = await asyncio.to_thread(path.read_bytes)
        return await self.ingest_bytes(
            data,
            source_uri=str(path),
            namespace=namespace,
            document_type=document_type,
            suffix=suffix,
            force=force,
        )

    async def ingest_directory(
        self,
        directory: Path,
        *,
        namespace: str | None = None,
        force: bool = False,
    ) -> list[IngestionResult]:
        def _discover() -> list[Path]:
            return sorted(
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            )

        results: list[IngestionResult] = []
        for path in await asyncio.to_thread(_discover):
            results.append(await self.ingest_path(path, namespace=namespace, force=force))
        return results

    async def delete_document(self, document_id: str, *, namespace: str | None = None) -> bool:
        namespace = namespace or self.settings.default_namespace
        await self.vectors.delete_document(document_id, namespace=namespace)
        return await self.documents.delete(document_id)
