"""Ingestion pipeline: bytes in, queryable chunks and vectors out."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from evidentia.ingestion.embeddings import HashingEmbedder
from evidentia.ingestion.pipeline import IngestionPipeline
from evidentia.llm import ScriptedLLM
from evidentia.models.document import ChunkLevel, DocumentType, PaperMetadata
from evidentia.storage.blobs import LocalBlobStore
from evidentia.storage.database import ChunkRepository, Database, DocumentRepository
from evidentia.storage.vectorstore import LocalStore

pytestmark = pytest.mark.integration

PAPER_MD = """# Agentic RAG for Multi-Hop QA

## Abstract

We evaluate agentic retrieval against conventional RAG on HotpotQA.
Hybrid retrieval with reranking reached Recall@10 of 0.87.

## Methodology

Reciprocal rank fusion combines dense and lexical result sets with k set to 60.

| System | Recall@10 |
|---|---|
| Dense | 0.78 |
| Hybrid | 0.87 |

Table 1: Retrieval quality.

## References

[1] Lewis et al. Retrieval-Augmented Generation. 2020.
"""


@pytest_asyncio.fixture
async def pipeline(settings: Any, tmp_path: Path) -> AsyncIterator[IngestionPipeline]:
    async with Database(":memory:") as database:
        yield IngestionPipeline(
            database=database,
            vector_store=LocalStore(path=None),
            embedder=HashingEmbedder(dimensions=256),
            blob_store=LocalBlobStore(tmp_path / "blobs"),
            llm=None,
            settings=settings,
        )


async def test_full_ingestion_produces_chunks_and_vectors(pipeline: IngestionPipeline) -> None:
    result = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )

    assert result.status == "indexed"
    assert result.skipped is False
    assert result.chunks_written > 0
    assert result.vectors_written > 0

    stored = await DocumentRepository(pipeline.db).get(result.document_id)
    assert stored is not None
    assert stored["status"] == "indexed"
    assert stored["document_type"] == DocumentType.RESEARCH_PAPER


async def test_only_retrieval_chunks_are_embedded(pipeline: IngestionPipeline) -> None:
    result = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    retrieval_count = await ChunkRepository(pipeline.db).count(
        namespace="ns", level=ChunkLevel.RETRIEVAL
    )
    assert result.vectors_written == retrieval_count
    assert result.chunks_written > retrieval_count  # parents and sentences also stored


async def test_reingesting_identical_bytes_is_skipped(pipeline: IngestionPipeline) -> None:
    """§34: same bytes, same versions -> no work."""
    first = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    second = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    assert second.skipped is True
    assert second.document_id == first.document_id
    assert second.chunks_written == 0


async def test_force_reindexes_and_leaves_no_stale_chunks(pipeline: IngestionPipeline) -> None:
    first = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    before = await ChunkRepository(pipeline.db).count(namespace="ns")

    second = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md", force=True
    )
    after = await ChunkRepository(pipeline.db).count(namespace="ns")

    assert second.skipped is False
    assert second.document_id == first.document_id, "force must re-index, not duplicate"
    assert after == before, "force re-index duplicated chunks instead of replacing them"

    documents = await DocumentRepository(pipeline.db).list(namespace="ns")
    assert len(documents) == 1


async def test_a_bumped_embedding_version_forces_reingestion(
    pipeline: IngestionPipeline,
) -> None:
    """§35: version changes must never be applied silently."""
    await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    pipeline.settings = pipeline.settings.model_copy(update={"embedding_version": "2026-09"})
    second = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    assert second.skipped is False


async def test_namespaces_do_not_share_documents(pipeline: IngestionPipeline) -> None:
    await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="tenant_a", suffix=".md"
    )
    second = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="tenant_b", suffix=".md"
    )
    assert second.skipped is False


async def test_vectors_carry_filterable_metadata(pipeline: IngestionPipeline) -> None:
    await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    store = pipeline.vectors
    assert isinstance(store, LocalStore)
    matches = await store.query([1.0] * 256, namespace="ns", top_k=1)
    payload = matches[0].metadata
    assert payload["document_id"]
    assert payload["section"]
    assert payload["embedding_model"] == "hashing-v1"
    assert payload["chunking_version"] == "research-v1"


async def test_metadata_extraction_is_used_when_an_llm_is_present(
    settings: Any, tmp_path: Path
) -> None:
    extracted = PaperMetadata(
        document_id="ignored-by-pipeline",
        title="Agentic RAG for Multi-Hop QA",
        authors=["Jane Doe"],
        publication_year=2026,
        datasets=["HotpotQA"],
        methods=["Reciprocal Rank Fusion"],
        document_type=DocumentType.RESEARCH_PAPER,
        extraction_confidence=0.9,
    )
    async with Database(":memory:") as database:
        store = LocalStore(path=None)
        pipeline = IngestionPipeline(
            database=database,
            vector_store=store,
            embedder=HashingEmbedder(dimensions=256),
            llm=ScriptedLLM([extracted]),
            settings=settings,
        )
        result = await pipeline.ingest_bytes(
            PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
        )

        assert result.metadata is not None
        # The pipeline's document_id is authoritative over whatever the model echoed.
        assert result.metadata.document_id == result.document_id
        assert result.metadata.datasets == ["HotpotQA"]

        matches = await store.query([1.0] * 256, namespace="ns", top_k=1)
        assert matches[0].metadata["publication_year"] == 2026
        assert matches[0].metadata["datasets"] == ["HotpotQA"]


async def test_extraction_failure_does_not_block_ingestion(settings: Any, tmp_path: Path) -> None:
    """A metadata failure must degrade, not fail the document."""

    class ExplodingLLM(ScriptedLLM):
        async def parse(self, schema: Any, **kwargs: Any) -> Any:
            raise RuntimeError("model unavailable")

    async with Database(":memory:") as database:
        pipeline = IngestionPipeline(
            database=database,
            vector_store=LocalStore(path=None),
            embedder=HashingEmbedder(dimensions=256),
            llm=ExplodingLLM(),
            settings=settings,
        )
        result = await pipeline.ingest_bytes(
            PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
        )
        assert result.status == "indexed"
        assert result.metadata is not None
        assert result.metadata.extraction_confidence == 0.0
        assert "metadata extraction fell back to heuristics" in result.warnings


async def test_blob_is_content_addressed(pipeline: IngestionPipeline) -> None:
    result = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    stored = await DocumentRepository(pipeline.db).get(result.document_id)
    assert stored is not None
    blob_uri = stored["blob_uri"]
    assert blob_uri and pipeline.blobs is not None
    assert pipeline.blobs.get(blob_uri) == PAPER_MD.encode()


async def test_ingest_path_rejects_unsupported_types(
    pipeline: IngestionPipeline, tmp_path: Path
) -> None:
    archive = tmp_path / "corpus.zip"
    archive.write_bytes(b"not really a zip")
    with pytest.raises(ValueError, match="Unsupported file type"):
        await pipeline.ingest_path(archive, namespace="ns")


async def test_ingest_directory_walks_supported_files(
    pipeline: IngestionPipeline, tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "nested").mkdir(parents=True)
    (corpus / "a.md").write_text(PAPER_MD)
    (corpus / "nested" / "b.txt").write_text("PLAIN NOTES\n\nSome retrieval commentary here.\n")
    (corpus / "skip.zip").write_bytes(b"ignored")

    results = await pipeline.ingest_directory(corpus, namespace="ns")
    assert len(results) == 2
    assert all(result.status == "indexed" for result in results)


async def test_delete_removes_chunks_and_vectors(pipeline: IngestionPipeline) -> None:
    result = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="ns", suffix=".md"
    )
    assert await pipeline.delete_document(result.document_id, namespace="ns") is True
    assert await ChunkRepository(pipeline.db).count(namespace="ns") == 0
    store = pipeline.vectors
    assert isinstance(store, LocalStore)
    assert await store.count(namespace="ns") == 0


async def test_same_document_in_two_namespaces_stays_isolated(
    pipeline: IngestionPipeline,
) -> None:
    """§8/§39: namespaces are the tenancy boundary.

    Regression: content-derived ids are the `documents` primary key, so identical bytes
    in a second namespace used to collide and silently overwrite the first tenant's row,
    leaving that tenant's chunks orphaned from their document.
    """
    first = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="tenant_a", suffix=".md"
    )
    second = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="tenant_b", suffix=".md"
    )

    assert first.document_id != second.document_id

    documents = DocumentRepository(pipeline.db)
    a_docs = await documents.list(namespace="tenant_a")
    b_docs = await documents.list(namespace="tenant_b")
    assert len(a_docs) == 1
    assert len(b_docs) == 1
    assert a_docs[0]["document_id"] != b_docs[0]["document_id"]

    chunks = ChunkRepository(pipeline.db)
    assert await chunks.count(namespace="tenant_a") > 0
    assert await chunks.count(namespace="tenant_b") > 0

    # Each tenant's chunks must belong to that tenant's document.
    for namespace, document_id in (
        ("tenant_a", first.document_id),
        ("tenant_b", second.document_id),
    ):
        rows = await pipeline.db.fetch_all(
            "SELECT DISTINCT document_id FROM chunks WHERE namespace = ?", (namespace,)
        )
        assert [row["document_id"] for row in rows] == [document_id]


async def test_deleting_one_tenants_document_leaves_the_other(
    pipeline: IngestionPipeline,
) -> None:
    first = await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="tenant_a", suffix=".md"
    )
    await pipeline.ingest_bytes(
        PAPER_MD.encode(), source_uri="paper.md", namespace="tenant_b", suffix=".md"
    )
    await pipeline.delete_document(first.document_id, namespace="tenant_a")

    assert await ChunkRepository(pipeline.db).count(namespace="tenant_a") == 0
    assert await ChunkRepository(pipeline.db).count(namespace="tenant_b") > 0
