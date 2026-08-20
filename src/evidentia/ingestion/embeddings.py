"""Embedding generation (design doc §35).

**Provider boundary (CLAUDE.md): this module and `retrieval/dense.py` are the only
places the OpenAI client may appear, and it is used exclusively for embeddings.**

Every produced vector is stamped with `(model, version)` so a model change can never be
applied silently — §35 requires a version bump, background re-embedding and an
evaluation gate before traffic switches.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from evidentia.config import Settings, get_settings
from evidentia.ingestion.tokens import truncate_to_tokens
from evidentia.observability import TransientProviderError, get_logger, resilient

logger = get_logger(__name__)

_WORD = re.compile(r"[a-z0-9@#.\-/]+")


@runtime_checkable
class Embedder(Protocol):
    """The seam between ingestion/retrieval and whichever embedding provider is active."""

    @property
    def model(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    """`text-embedding-3-*` via the OpenAI client."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int = 128,
        max_input_tokens: int = 8_000,
        timeout: float = 60.0,
    ) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._max_input_tokens = max_input_tokens

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @resilient()
    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        from openai import APIConnectionError, APIStatusError, RateLimitError

        try:
            response = await self._client.embeddings.create(
                model=self._model,
                input=texts,
                dimensions=self._dimensions,
            )
        except (RateLimitError, APIConnectionError) as error:
            raise TransientProviderError(f"openai embeddings unavailable: {error}") from error
        except APIStatusError as error:
            if error.status_code >= 500:
                raise TransientProviderError(f"openai embeddings 5xx: {error}") from error
            raise
        # The API preserves input order, but `index` is authoritative — sort by it.
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = [truncate_to_tokens(text, self._max_input_tokens) or " " for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(prepared), self._batch_size):
            batch = prepared[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch))
            logger.debug(
                "embedded_batch",
                model=self._model,
                count=len(batch),
                completed=len(vectors),
                total=len(prepared),
            )
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        result = await self.embed_documents([text])
        return result[0]


class HashingEmbedder:
    """Deterministic offline embedder: L2-normalized hashed bag of words.

    This is a genuine lexical embedder rather than a stub — shared vocabulary produces
    genuine cosine similarity, so the local backend is usable for demos and integration
    tests without an API key. It has no semantic generalization: synonyms and paraphrases
    score near zero. Never publish a retrieval metric measured under it (see §35 and the
    Recall@10 gate).
    """

    def __init__(self, *, dimensions: int = 256, model: str = "hashing-v1") -> None:
        self._dimensions = dimensions
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _vector(self, text: str) -> list[float]:
        vector = np.zeros(self._dimensions, dtype=np.float32)
        tokens = _WORD.findall(text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return [float(value) for value in vector]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_embedder(settings: Settings | None = None) -> Embedder:
    """Select the embedder named by `EMBEDDING_BACKEND`."""
    config = settings or get_settings()
    if config.embedding_backend == "openai":
        if config.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY is required for the openai embedding backend")
        return OpenAIEmbedder(
            api_key=config.openai_api_key.get_secret_value(),
            model=config.embedding_model,
            dimensions=config.embedding_dimensions,
            batch_size=config.embedding_batch_size,
            max_input_tokens=config.embedding_max_input_tokens,
            timeout=config.request_timeout_seconds,
        )
    return HashingEmbedder(dimensions=config.embedding_dimensions)
