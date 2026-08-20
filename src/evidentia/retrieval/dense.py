"""Dense semantic retrieval (design doc §9).

**Provider boundary (CLAUDE.md): the OpenAI client reaches this module only through
`Embedder`, and only to embed the query.**
"""

from __future__ import annotations

from evidentia.ingestion.embeddings import Embedder
from evidentia.models.retrieval import RankedEvidence
from evidentia.storage.vectorstore import Filter, VectorStore


class DenseRetriever:
    """Embeds the query, then does an approximate nearest-neighbour search."""

    def __init__(self, *, vector_store: VectorStore, embedder: Embedder) -> None:
        self.vectors = vector_store
        self.embedder = embedder

    async def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int = 30,
        metadata_filter: Filter | None = None,
    ) -> list[RankedEvidence]:
        vector = await self.embedder.embed_query(query)
        matches = await self.vectors.query(
            vector,
            namespace=namespace,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )
        return [
            RankedEvidence(
                chunk_id=match.chunk_id,
                document_id=match.metadata.get("document_id"),
                text=str(match.metadata.get("text", "")),
                title=match.metadata.get("title"),
                section=match.metadata.get("section"),
                subsection=match.metadata.get("subsection"),
                page_number=match.metadata.get("page_number"),
                source_uri=match.metadata.get("source_uri"),
                parent_chunk_id=match.metadata.get("parent_chunk_id"),
                dense_rank=rank,
                dense_score=match.score,
                metadata=match.metadata,
            )
            for rank, match in enumerate(matches, start=1)
        ]
