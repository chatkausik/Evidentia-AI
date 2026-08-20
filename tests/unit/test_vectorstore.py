from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from evidentia.storage.vectorstore import (
    LocalStore,
    VectorRecord,
    VectorStore,
    build_vector_store,
    matches_filter,
)

META = {
    "document_id": "doc_1",
    "publication_year": 2026,
    "datasets": ["HotpotQA"],
    "section": "results",
}


# ------------------------------------------------------------------ filter semantics


@pytest.mark.parametrize(
    ("metadata_filter", "expected"),
    [
        (None, True),
        ({}, True),
        ({"section": "results"}, True),
        ({"section": "abstract"}, False),
        ({"datasets": "HotpotQA"}, True),  # bare equality against a list field
        ({"datasets": "TriviaQA"}, False),
        ({"publication_year": {"$gte": 2024}}, True),
        ({"publication_year": {"$gte": 2027}}, False),
        ({"publication_year": {"$lt": 2027, "$gt": 2020}}, True),
        ({"datasets": {"$in": ["HotpotQA", "NQ"]}}, True),
        ({"datasets": {"$nin": ["HotpotQA"]}}, False),
        ({"section": {"$ne": "abstract"}}, True),
        ({"$and": [{"section": "results"}, {"publication_year": {"$gte": 2024}}]}, True),
        ({"$and": [{"section": "results"}, {"publication_year": {"$gte": 2030}}]}, False),
        ({"$or": [{"section": "abstract"}, {"section": "results"}]}, True),
        ({"missing_field": {"$gte": 5}}, False),
    ],
)
def test_filter_matching(metadata_filter: Any, expected: bool) -> None:
    assert matches_filter(META, metadata_filter) is expected


def test_unknown_operator_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported metadata filter operator"):
        matches_filter(META, {"publication_year": {"$regex": ".*"}})


# ----------------------------------------------------------------------- local store


@pytest.fixture
def store() -> LocalStore:
    return LocalStore(path=None)


def record(chunk_id: str, values: list[float], **metadata: Any) -> VectorRecord:
    return VectorRecord(chunk_id=chunk_id, values=values, metadata=metadata)


async def test_upsert_and_query_ranks_by_cosine(store: LocalStore) -> None:
    await store.upsert(
        [
            record("a", [1.0, 0.0], document_id="doc_1"),
            record("b", [0.0, 1.0], document_id="doc_1"),
            record("c", [0.9, 0.1], document_id="doc_1"),
        ],
        namespace="ns",
    )
    matches = await store.query([1.0, 0.0], namespace="ns", top_k=3)
    assert [m.chunk_id for m in matches] == ["a", "c", "b"]
    assert matches[0].score == pytest.approx(1.0)


async def test_query_respects_top_k(store: LocalStore) -> None:
    await store.upsert([record(str(i), [float(i), 1.0]) for i in range(10)], namespace="ns")
    assert len(await store.query([1.0, 1.0], namespace="ns", top_k=4)) == 4


async def test_query_applies_metadata_filters(store: LocalStore) -> None:
    await store.upsert(
        [
            record("a", [1.0, 0.0], section="results", publication_year=2026),
            record("b", [1.0, 0.0], section="abstract", publication_year=2020),
        ],
        namespace="ns",
    )
    matches = await store.query(
        [1.0, 0.0], namespace="ns", top_k=5, metadata_filter={"section": "results"}
    )
    assert [m.chunk_id for m in matches] == ["a"]


async def test_namespaces_are_isolated(store: LocalStore) -> None:
    await store.upsert([record("a", [1.0, 0.0])], namespace="tenant_one")
    assert await store.query([1.0, 0.0], namespace="tenant_two", top_k=5) == []
    assert await store.count(namespace="tenant_one") == 1
    assert await store.count(namespace="tenant_two") == 0


async def test_upsert_overwrites_by_id(store: LocalStore) -> None:
    await store.upsert([record("a", [1.0, 0.0], version=1)], namespace="ns")
    await store.upsert([record("a", [0.0, 1.0], version=2)], namespace="ns")
    assert await store.count(namespace="ns") == 1
    matches = await store.query([0.0, 1.0], namespace="ns", top_k=1)
    assert matches[0].metadata["version"] == 2


async def test_delete_document_removes_all_its_chunks(store: LocalStore) -> None:
    await store.upsert(
        [
            record("a", [1.0, 0.0], document_id="doc_1"),
            record("b", [0.0, 1.0], document_id="doc_1"),
            record("c", [1.0, 1.0], document_id="doc_2"),
        ],
        namespace="ns",
    )
    assert await store.delete_document("doc_1", namespace="ns") == 2
    assert await store.count(namespace="ns") == 1


async def test_zero_vector_does_not_produce_nan(store: LocalStore) -> None:
    await store.upsert([record("zero", [0.0, 0.0]), record("a", [1.0, 0.0])], namespace="ns")
    matches = await store.query([1.0, 0.0], namespace="ns", top_k=2)
    assert [m.chunk_id for m in matches] == ["a", "zero"]
    assert matches[1].score == -1.0


async def test_empty_namespace_and_empty_upsert(store: LocalStore) -> None:
    assert await store.query([1.0, 0.0], namespace="ns", top_k=5) == []
    assert await store.upsert([], namespace="ns") == 0


async def test_persistence_survives_a_new_instance(tmp_path: Path) -> None:
    """`ingest` and `search` are separate processes; the local store must persist."""
    first = LocalStore(path=tmp_path / "vectors")
    await first.upsert([record("a", [1.0, 0.0], document_id="doc_1")], namespace="ns")

    second = LocalStore(path=tmp_path / "vectors")
    matches = await second.query([1.0, 0.0], namespace="ns", top_k=1)
    assert [m.chunk_id for m in matches] == ["a"]
    assert matches[0].metadata["document_id"] == "doc_1"


async def test_persisted_delete_is_durable(tmp_path: Path) -> None:
    first = LocalStore(path=tmp_path / "vectors")
    await first.upsert([record("a", [1.0, 0.0], document_id="doc_1")], namespace="ns")
    await first.delete_document("doc_1", namespace="ns")
    assert await LocalStore(path=tmp_path / "vectors").count(namespace="ns") == 0


# ------------------------------------------------------------------------- selection


def test_build_selects_local_backend(make_settings: Any, tmp_path: Path) -> None:
    store = build_vector_store(make_settings(data_dir=tmp_path))
    assert isinstance(store, LocalStore)
    assert isinstance(store, VectorStore)


def test_build_selects_pinecone_backend(make_settings: Any) -> None:
    from evidentia.storage.vectorstore import PineconeStore

    store = build_vector_store(make_settings(vector_backend="pinecone", pinecone_api_key="pc-test"))
    assert isinstance(store, PineconeStore)
    assert isinstance(store, VectorStore)
    assert store.index_name == "research-evidence"
