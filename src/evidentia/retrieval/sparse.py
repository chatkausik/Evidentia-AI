"""Lexical / sparse retrieval (design doc §9).

Backed by SQLite FTS5's BM25 rather than a Pinecone sparse index — see the deliberate
deviation recorded in CLAUDE.md. Lexical retrieval is what catches exact technical terms
(`Recall@10`, `HotpotQA`, a specific model name) that dense embeddings blur away.
"""

from __future__ import annotations

from collections.abc import Sequence

from evidentia.models.retrieval import RankedEvidence
from evidentia.storage.database import ChunkRepository


class SparseRetriever:
    """BM25 over retrieval-level chunks."""

    def __init__(self, *, chunks: ChunkRepository) -> None:
        self.chunks = chunks

    async def search(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int = 30,
        document_ids: Sequence[str] | None = None,
        sections: Sequence[str] | None = None,
    ) -> list[RankedEvidence]:
        hits = await self.chunks.search_bm25(
            query,
            namespace=namespace,
            top_k=top_k,
            document_ids=document_ids,
            sections=sections,
        )
        if not hits:
            return []

        chunks = {
            chunk.chunk_id: chunk
            for chunk in await self.chunks.get_many([chunk_id for chunk_id, _ in hits])
        }
        evidence: list[RankedEvidence] = []
        for rank, (chunk_id, score) in enumerate(hits, start=1):
            chunk = chunks.get(chunk_id)
            if chunk is None:
                continue
            evidence.append(
                RankedEvidence(
                    chunk_id=chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    page_number=chunk.page_number,
                    parent_chunk_id=chunk.parent_chunk_id,
                    sparse_rank=rank,
                    sparse_score=score,
                )
            )
        return evidence
