"""Application configuration.

All tunables live here so that ablation experiments (design doc §24) can vary a single
knob without touching call sites. Values are read from the environment / `.env`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

VectorBackend = Literal["pinecone", "local"]
EmbeddingBackend = Literal["openai", "hashing"]
RerankBackend = Literal["cohere", "none"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
        # Aliased fields (EVIDENTIA_*) must still be constructible by field name,
        # otherwise `Settings(vector_backend=...)` is silently ignored.
        populate_by_name=True,
    )

    # ------------------------------------------------------------------ providers
    # Provider boundary (CLAUDE.md): Anthropic = agents, OpenAI = embeddings only,
    # Cohere = reranking only. Never cross these.
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    cohere_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None

    # ------------------------------------------------------------------ models
    llm_model: str = "claude-opus-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    llm_max_tokens: int = 16_000

    # "hashing" is a deterministic offline embedder for tests and demos. It is a real
    # lexical embedder, not a stub, but it is materially weaker than a trained model —
    # never report a retrieval metric produced under it as a headline number.
    embedding_backend: EmbeddingBackend = "openai"
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072
    embedding_batch_size: int = 128
    #: OpenAI's per-input ceiling for text-embedding-3-*.
    embedding_max_input_tokens: int = 8_000
    # "none" disables reranking entirely. It is an explicit choice rather than a silent
    # fallback: reranking is what turns recall into precision (§11), and quietly skipping
    # it would make NDCG and faithfulness numbers incomparable across runs.
    rerank_backend: RerankBackend = "cohere"
    rerank_model: str = "rerank-v3.5"
    rerank_max_tokens_per_doc: int = 4_096

    # ------------------------------------------------------------------ versions
    # Invariants §34/§35: these participate in the idempotency key and must be bumped
    # deliberately, never silently changed.
    chunking_version: str = "research-v1"
    embedding_version: str = "2026-08"

    # ------------------------------------------------------------------ storage
    vector_backend: VectorBackend = Field(default="local", alias="EVIDENTIA_VECTOR_BACKEND")
    db_path: Path = Field(default=Path("./data/evidentia.db"), alias="EVIDENTIA_DB_PATH")
    data_dir: Path = Field(default=Path("./data"), alias="EVIDENTIA_DATA_DIR")

    pinecone_index: str = "research-evidence"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    default_namespace: str = "default"

    # ------------------------------------------------------------------ chunking (§6)
    parent_chunk_tokens: int = 1200
    parent_chunk_tokens_min: int = 800
    parent_chunk_tokens_max: int = 1600
    retrieval_chunk_tokens: int = 450
    retrieval_chunk_tokens_min: int = 300
    retrieval_chunk_tokens_max: int = 600
    chunk_overlap_tokens: int = 60

    # ------------------------------------------------------------------ retrieval (§9, §11)
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rrf_k: int = 60
    fusion_top_k: int = 30
    rerank_top_k: int = 8

    # ------------------------------------------------------------------ reliability (§36)
    request_timeout_seconds: float = 60.0
    retry_attempts: int = 4
    retry_min_seconds: float = 1.0
    retry_max_seconds: float = 15.0

    # ------------------------------------------------------------------ logging
    log_level: str = "INFO"
    log_json: bool = True

    @field_validator(
        "anthropic_api_key",
        "openai_api_key",
        "cohere_api_key",
        "pinecone_api_key",
        mode="after",
    )
    @classmethod
    def _blank_secret_is_unset(cls, value: SecretStr | None) -> SecretStr | None:
        """`FOO_API_KEY=` in a .env means "not configured", not "configured as empty"."""
        if value is not None and not value.get_secret_value().strip():
            return None
        return value

    @property
    def active_embedding_model(self) -> str:
        """The model identifier stamped onto records (§35)."""
        return self.embedding_model if self.embedding_backend == "openai" else "hashing-v1"

    @model_validator(mode="after")
    def _check_backend_credentials(self) -> Settings:
        if self.embedding_backend == "openai" and self.openai_api_key is None:
            raise ValueError(
                "EMBEDDING_BACKEND=openai requires OPENAI_API_KEY. "
                "Use EMBEDDING_BACKEND=hashing for offline runs."
            )
        if self.rerank_backend == "cohere" and self.cohere_api_key is None:
            raise ValueError(
                "RERANK_BACKEND=cohere requires COHERE_API_KEY. "
                "Set RERANK_BACKEND=none to run the pipeline without reranking."
            )
        if self.vector_backend == "pinecone" and self.pinecone_api_key is None:
            raise ValueError(
                "EVIDENTIA_VECTOR_BACKEND=pinecone requires PINECONE_API_KEY. "
                "Use EVIDENTIA_VECTOR_BACKEND=local for offline runs."
            )
        return self

    def ensure_directories(self) -> None:
        """Create the local data directories. Safe to call repeatedly."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "blobs").mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton. Call `get_settings.cache_clear()` in tests."""
    return Settings()
