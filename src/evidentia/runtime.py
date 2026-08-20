"""Composition root.

Assembles the object graph from settings in one place, so the CLI (M1), the API (M5) and
the research graph (M2) all wire the same components the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import Self

from evidentia.config import Settings, get_settings
from evidentia.ingestion.embeddings import Embedder, build_embedder
from evidentia.ingestion.pipeline import IngestionPipeline
from evidentia.llm import StructuredLLM, build_llm
from evidentia.observability import configure_logging, get_logger
from evidentia.retrieval.classifier import QueryClassifier
from evidentia.retrieval.dense import DenseRetriever
from evidentia.retrieval.hybrid import HybridRetriever
from evidentia.retrieval.reranker import Reranker, build_reranker
from evidentia.retrieval.sparse import SparseRetriever
from evidentia.storage.blobs import LocalBlobStore
from evidentia.storage.database import ChunkRepository, Database, DocumentRepository
from evidentia.storage.vectorstore import VectorStore, build_vector_store

logger = get_logger(__name__)


@dataclass(slots=True)
class Runtime:
    """Everything a command needs, already wired together."""

    settings: Settings
    database: Database
    documents: DocumentRepository
    chunks: ChunkRepository
    vector_store: VectorStore
    embedder: Embedder
    reranker: Reranker
    retriever: HybridRetriever
    pipeline: IngestionPipeline
    llm: StructuredLLM | None

    @classmethod
    async def create(cls, settings: Settings | None = None) -> Self:
        config = settings or get_settings()
        configure_logging(level=config.log_level, json_output=config.log_json)
        config.ensure_directories()

        database = await Database(config.db_path).connect()
        documents = DocumentRepository(database)
        chunks = ChunkRepository(database)

        vector_store = build_vector_store(config)
        embedder = build_embedder(config)
        reranker = build_reranker(config)

        # The LLM is optional: ingestion and retrieval both degrade to deterministic
        # heuristics without it, which keeps the corpus usable when no key is configured.
        llm: StructuredLLM | None = None
        if config.anthropic_api_key is not None:
            llm = build_llm(config)
        else:
            logger.warning(
                "llm_unavailable",
                reason="ANTHROPIC_API_KEY is not set",
                effect="metadata extraction and query classification fall back to heuristics",
            )

        dense = DenseRetriever(vector_store=vector_store, embedder=embedder)
        sparse = SparseRetriever(chunks=chunks)

        return cls(
            settings=config,
            database=database,
            documents=documents,
            chunks=chunks,
            vector_store=vector_store,
            embedder=embedder,
            reranker=reranker,
            retriever=HybridRetriever(
                dense=dense,
                sparse=sparse,
                reranker=reranker,
                classifier=QueryClassifier(llm=llm),
                settings=config,
            ),
            pipeline=IngestionPipeline(
                database=database,
                vector_store=vector_store,
                embedder=embedder,
                blob_store=LocalBlobStore(config.data_dir / "blobs"),
                llm=llm,
                settings=config,
            ),
            llm=llm,
        )

    async def close(self) -> None:
        await self.vector_store.close()
        await self.database.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()
