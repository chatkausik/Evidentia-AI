"""Cross-encoder reranking (design doc §11).

**Provider boundary (CLAUDE.md): this is the only module permitted to import `cohere`.**

Initial retrieval maximizes recall; reranking maximizes precision. The reranker sees the
query and the chunk together, so it can judge relevance in a way that no independent
embedding comparison can.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from evidentia.config import Settings, get_settings
from evidentia.models.retrieval import RankedEvidence
from evidentia.observability import TransientProviderError, get_logger, resilient

logger = get_logger(__name__)


@runtime_checkable
class Reranker(Protocol):
    @property
    def model(self) -> str: ...

    async def rerank(
        self, query: str, candidates: Sequence[RankedEvidence], *, top_k: int
    ) -> list[RankedEvidence]: ...


class CohereReranker:
    """`rerank-v3.5` via the Cohere v2 client."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "rerank-v3.5",
        max_tokens_per_doc: int = 4_096,
        timeout: float = 60.0,
    ) -> None:
        import cohere

        self._client = cohere.AsyncClientV2(api_key=api_key, timeout=timeout)
        self._model = model
        self._max_tokens_per_doc = max_tokens_per_doc

    @property
    def model(self) -> str:
        return self._model

    @resilient()
    async def _call(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        try:
            response = await self._client.rerank(
                model=self._model,
                query=query,
                documents=documents,
                top_n=top_n,
                max_tokens_per_doc=self._max_tokens_per_doc,
            )
        except Exception as error:
            raise TransientProviderError(f"cohere rerank failed: {error}") from error
        return [(item.index, float(item.relevance_score)) for item in response.results]

    async def rerank(
        self, query: str, candidates: Sequence[RankedEvidence], *, top_k: int
    ) -> list[RankedEvidence]:
        if not candidates:
            return []

        documents = [candidate.text for candidate in candidates]
        scored = await self._call(query, documents, min(top_k, len(candidates)))

        reranked: list[RankedEvidence] = []
        for final_rank, (index, score) in enumerate(scored, start=1):
            reranked.append(
                candidates[index].model_copy(
                    update={"rerank_score": score, "final_rank": final_rank}
                )
            )
        return reranked


class NoOpReranker:
    """Passes fusion order through untouched, for `RERANK_BACKEND=none`.

    It does not invent a `rerank_score`; downstream code and the §24 ablation table can
    therefore tell a genuinely unranked run from a reranked one.
    """

    @property
    def model(self) -> str:
        return "none"

    async def rerank(
        self, query: str, candidates: Sequence[RankedEvidence], *, top_k: int
    ) -> list[RankedEvidence]:
        return [
            candidate.model_copy(update={"final_rank": rank})
            for rank, candidate in enumerate(candidates[:top_k], start=1)
        ]


def build_reranker(settings: Settings | None = None) -> Reranker:
    config = settings or get_settings()
    if config.rerank_backend == "none":
        return NoOpReranker()
    if config.cohere_api_key is None:
        raise ValueError("COHERE_API_KEY is required for the cohere rerank backend")
    return CohereReranker(
        api_key=config.cohere_api_key.get_secret_value(),
        model=config.rerank_model,
        max_tokens_per_doc=config.rerank_max_tokens_per_doc,
        timeout=config.request_timeout_seconds,
    )
