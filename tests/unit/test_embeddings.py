from __future__ import annotations

import math
from typing import Any

import pytest

from evidentia.ingestion.embeddings import Embedder, HashingEmbedder, build_embedder


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimensions=256)


async def test_dimensions_are_respected(embedder: HashingEmbedder) -> None:
    vectors = await embedder.embed_documents(["hybrid retrieval"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 256


async def test_embedding_is_deterministic(embedder: HashingEmbedder) -> None:
    first = await embedder.embed_query("agentic rag multi-hop")
    second = await embedder.embed_query("agentic rag multi-hop")
    assert first == second


async def test_vectors_are_l2_normalized(embedder: HashingEmbedder) -> None:
    vector = await embedder.embed_query("reciprocal rank fusion")
    assert math.sqrt(sum(value * value for value in vector)) == pytest.approx(1.0, abs=1e-5)


async def test_shared_vocabulary_scores_higher_than_unrelated_text(
    embedder: HashingEmbedder,
) -> None:
    query = await embedder.embed_query("hybrid retrieval reranking recall")
    related = await embedder.embed_query("hybrid retrieval improves recall with reranking")
    unrelated = await embedder.embed_query("kitchen recipes for sourdough bread")
    assert cosine(query, related) > cosine(query, unrelated)


async def test_query_and_document_paths_agree(embedder: HashingEmbedder) -> None:
    text = "reciprocal rank fusion with k equal to 60"
    assert await embedder.embed_query(text) == (await embedder.embed_documents([text]))[0]


async def test_empty_input_is_handled(embedder: HashingEmbedder) -> None:
    assert await embedder.embed_documents([]) == []
    assert all(value == 0.0 for value in await embedder.embed_query("!!!"))


async def test_batching_preserves_order_and_count(embedder: HashingEmbedder) -> None:
    texts = [f"document number {i} about retrieval" for i in range(50)]
    vectors = await embedder.embed_documents(texts)
    assert len(vectors) == 50
    assert vectors[7] == await embedder.embed_query(texts[7])


def test_build_selects_hashing_backend(make_settings: Any) -> None:
    built = build_embedder(make_settings())
    assert isinstance(built, HashingEmbedder)
    assert isinstance(built, Embedder)
    assert built.model == "hashing-v1"


def test_openai_backend_requires_a_key(make_settings: Any) -> None:
    with pytest.raises(ValueError, match="requires OPENAI_API_KEY"):
        make_settings(embedding_backend="openai")


def test_active_embedding_model_reflects_the_backend(make_settings: Any) -> None:
    assert make_settings().active_embedding_model == "hashing-v1"
    configured = make_settings(embedding_backend="openai", openai_api_key="sk-test")
    assert configured.active_embedding_model == "text-embedding-3-large"
