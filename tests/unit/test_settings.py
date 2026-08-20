from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from evidentia.config.settings import Settings


def test_defaults_are_offline_and_local(make_settings: Any) -> None:
    settings: Settings = make_settings()
    assert settings.vector_backend == "local"
    assert settings.llm_model == "claude-opus-5"
    assert settings.embedding_model == "text-embedding-3-large"
    assert settings.rerank_model == "rerank-v3.5"


def test_pinecone_backend_requires_a_key(make_settings: Any) -> None:
    with pytest.raises(ValueError, match="requires PINECONE_API_KEY"):
        make_settings(vector_backend="pinecone")


def test_pinecone_backend_accepts_a_key(make_settings: Any) -> None:
    settings: Settings = make_settings(vector_backend="pinecone", pinecone_api_key="pc-test")
    assert settings.vector_backend == "pinecone"
    # Secrets must not leak through repr/str.
    assert "pc-test" not in repr(settings)


def test_retrieval_funnel_narrows_monotonically(make_settings: Any) -> None:
    """§9: dense/sparse -> RRF -> rerank must be a narrowing funnel."""
    settings: Settings = make_settings()
    assert settings.fusion_top_k <= settings.dense_top_k + settings.sparse_top_k
    assert settings.rerank_top_k < settings.fusion_top_k


def test_chunk_sizes_respect_the_design_envelope(make_settings: Any) -> None:
    """§6: retrieval chunks 300-600 tokens nested inside parent chunks 800-1600."""
    settings: Settings = make_settings()
    assert (
        settings.retrieval_chunk_tokens_min
        <= settings.retrieval_chunk_tokens
        <= settings.retrieval_chunk_tokens_max
    )
    assert (
        settings.parent_chunk_tokens_min
        <= settings.parent_chunk_tokens
        <= settings.parent_chunk_tokens_max
    )
    assert settings.retrieval_chunk_tokens_max < settings.parent_chunk_tokens_min


def test_ensure_directories_creates_the_tree(make_settings: Any, tmp_path: Path) -> None:
    target = tmp_path / "nested" / "data"
    settings: Settings = make_settings(data_dir=target, db_path=target / "db" / "evidentia.db")
    # Guards against aliased fields silently ignoring by-name construction.
    assert settings.data_dir == target
    assert not target.exists()

    settings.ensure_directories()

    assert target.is_dir()
    assert (target / "blobs").is_dir()
    assert settings.db_path.parent.is_dir()


def test_blank_api_key_is_treated_as_unset(make_settings: Any) -> None:
    """`COHERE_API_KEY=` in a .env means not configured, not configured-as-empty."""
    settings: Settings = make_settings(cohere_api_key="", openai_api_key="   ")
    assert settings.cohere_api_key is None
    assert settings.openai_api_key is None


def test_blank_pinecone_key_still_fails_the_backend_check(make_settings: Any) -> None:
    with pytest.raises(ValueError, match="requires PINECONE_API_KEY"):
        make_settings(vector_backend="pinecone", pinecone_api_key="")


def test_pinecone_placement_is_configurable(make_settings: Any) -> None:
    settings: Settings = make_settings(pinecone_cloud="gcp", pinecone_region="us-central1")
    assert (settings.pinecone_cloud, settings.pinecone_region) == ("gcp", "us-central1")
