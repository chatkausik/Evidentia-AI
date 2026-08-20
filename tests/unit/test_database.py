from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest_asyncio

from evidentia.ingestion.chunker import chunk_document
from evidentia.ingestion.parser import parse_document
from evidentia.models.document import ChunkLevel
from evidentia.storage.database import (
    ChunkRepository,
    Database,
    DocumentRepository,
    MetadataRepository,
    to_fts_query,
)

DOC_MD = """# Hybrid Retrieval Study

## Abstract

Hybrid retrieval fuses dense and lexical search. It reports Recall@10 of 0.87 on HotpotQA.

## Results

Dense retrieval alone reached Recall@10 of 0.78. Reranking lifted NDCG@10 to 0.91.
The reranker cannot recover evidence that retrieval never surfaced.
"""


@pytest_asyncio.fixture
async def db() -> AsyncIterator[Database]:
    async with Database(":memory:") as database:
        yield database


@pytest_asyncio.fixture
async def seeded(db: Database, settings: Any) -> dict[str, Any]:
    document = parse_document(DOC_MD.encode(), source_uri="study.md", document_id="doc_1")
    chunks = chunk_document(document, settings=settings)

    documents = DocumentRepository(db)
    await documents.upsert(
        document,
        namespace="test",
        chunking_version=settings.chunking_version,
        embedding_model=settings.embedding_model,
        embedding_version=settings.embedding_version,
    )
    inserted = await ChunkRepository(db).insert_many(chunks, namespace="test")
    return {"document": document, "chunks": chunks, "inserted": inserted}


# ----------------------------------------------------------------- FTS query building


def test_fts_query_quotes_punctuation_heavy_terms() -> None:
    assert to_fts_query("Recall@10") == '"Recall@10"'


def test_fts_query_ors_terms() -> None:
    assert to_fts_query("agentic rag") == '"agentic" OR "rag"'


def test_fts_query_is_empty_for_punctuation_only() -> None:
    assert to_fts_query("?? !!") == ""


def test_fts_query_neutralizes_operators() -> None:
    """A raw `NOT`/`*`/quote would otherwise be FTS5 syntax."""
    built = to_fts_query('dense NOT sparse "quoted*')
    assert built == '"dense" OR "NOT" OR "sparse" OR "quoted"'


# ------------------------------------------------------------------------ persistence


async def test_schema_is_created(db: Database) -> None:
    rows = await db.fetch_all("SELECT name FROM sqlite_master WHERE type = 'table'")
    names = {row["name"] for row in rows}
    assert {"documents", "chunks", "research_runs", "claims", "evidence", "agent_events"} <= names


async def test_documents_and_chunks_round_trip(db: Database, seeded: dict[str, Any]) -> None:
    documents = DocumentRepository(db)
    stored = await documents.get("doc_1")
    assert stored is not None
    assert stored["title"] == "Hybrid Retrieval Study"
    assert stored["namespace"] == "test"

    chunks = ChunkRepository(db)
    assert await chunks.count(namespace="test") == seeded["inserted"]
    assert await chunks.count(namespace="test", level=ChunkLevel.RETRIEVAL) > 0


async def test_idempotency_key_detects_a_duplicate(
    db: Database, seeded: dict[str, Any], settings: Any
) -> None:
    """§34: same bytes + same versions means skip."""
    documents = DocumentRepository(db)
    found = await documents.find_identical(
        namespace="test",
        content_hash=seeded["document"].content_hash,
        chunking_version=settings.chunking_version,
        embedding_model=settings.embedding_model,
        embedding_version=settings.embedding_version,
    )
    assert found == "doc_1"


async def test_a_changed_chunking_version_is_not_a_duplicate(
    db: Database, seeded: dict[str, Any], settings: Any
) -> None:
    """§35: bumping a version must force re-ingestion."""
    documents = DocumentRepository(db)
    found = await documents.find_identical(
        namespace="test",
        content_hash=seeded["document"].content_hash,
        chunking_version="research-v2",
        embedding_model=settings.embedding_model,
        embedding_version=settings.embedding_version,
    )
    assert found is None


async def test_namespace_isolates_documents(
    db: Database, seeded: dict[str, Any], settings: Any
) -> None:
    documents = DocumentRepository(db)
    found = await documents.find_identical(
        namespace="other-tenant",
        content_hash=seeded["document"].content_hash,
        chunking_version=settings.chunking_version,
        embedding_model=settings.embedding_model,
        embedding_version=settings.embedding_version,
    )
    assert found is None


async def test_deleting_a_document_cascades_to_chunks(db: Database, seeded: dict[str, Any]) -> None:
    assert await DocumentRepository(db).delete("doc_1") is True
    assert await ChunkRepository(db).count(namespace="test") == 0


async def test_parent_expansion(db: Database, seeded: dict[str, Any]) -> None:
    chunks = ChunkRepository(db)
    retrieval = next(c for c in seeded["chunks"] if c.level is ChunkLevel.RETRIEVAL)
    parent = await chunks.get_parent(retrieval.chunk_id)
    assert parent is not None
    assert parent.level is ChunkLevel.PARENT
    assert retrieval.text[:40] in parent.text


async def test_get_many_preserves_request_order(db: Database, seeded: dict[str, Any]) -> None:
    ids = [c.chunk_id for c in seeded["chunks"] if c.level is ChunkLevel.RETRIEVAL][:3]
    fetched = await ChunkRepository(db).get_many(list(reversed(ids)))
    assert [c.chunk_id for c in fetched] == list(reversed(ids))


# ------------------------------------------------------------------------ BM25 search


async def test_bm25_finds_a_lexical_match(db: Database, seeded: dict[str, Any]) -> None:
    results = await ChunkRepository(db).search_bm25("HotpotQA", namespace="test", top_k=10)
    assert results
    chunk = await ChunkRepository(db).get(results[0][0])
    assert chunk is not None and "HotpotQA" in chunk.text


async def test_bm25_scores_are_positive_and_ordered(db: Database, seeded: dict[str, Any]) -> None:
    results = await ChunkRepository(db).search_bm25(
        "retrieval recall reranking", namespace="test", top_k=10
    )
    assert len(results) >= 2
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


async def test_bm25_returns_only_retrieval_level_chunks(
    db: Database, seeded: dict[str, Any]
) -> None:
    results = await ChunkRepository(db).search_bm25("retrieval", namespace="test", top_k=50)
    chunks = await ChunkRepository(db).get_many([chunk_id for chunk_id, _ in results])
    assert chunks
    assert all(chunk.level is ChunkLevel.RETRIEVAL for chunk in chunks)


async def test_bm25_respects_the_namespace(db: Database, seeded: dict[str, Any]) -> None:
    assert await ChunkRepository(db).search_bm25("HotpotQA", namespace="other", top_k=10) == []


async def test_bm25_survives_a_query_full_of_operators(
    db: Database, seeded: dict[str, Any]
) -> None:
    """Raw FTS5 syntax in a user query must not raise."""
    results = await ChunkRepository(db).search_bm25(
        'Recall@10 AND (NOT dense) OR "unterminated', namespace="test", top_k=10
    )
    assert isinstance(results, list)


async def test_bm25_index_is_cleaned_up_on_delete(db: Database, seeded: dict[str, Any]) -> None:
    await DocumentRepository(db).delete("doc_1")
    assert await ChunkRepository(db).search_bm25("HotpotQA", namespace="test", top_k=10) == []


async def test_metadata_round_trips(db: Database, seeded: dict[str, Any]) -> None:
    await DocumentRepository(db).set_metadata("doc_1", {"datasets": ["HotpotQA"], "year": 2026})
    payload = await MetadataRepository(db).get("doc_1")
    assert payload == {"datasets": ["HotpotQA"], "year": 2026}


async def test_metadata_get_many_backfills_document_fields(
    db: Database, seeded: dict[str, Any]
) -> None:
    payloads = await MetadataRepository(db).get_many(["doc_1"])
    assert payloads["doc_1"]["title"] == "Hybrid Retrieval Study"
    assert payloads["doc_1"]["source_uri"] == "study.md"
