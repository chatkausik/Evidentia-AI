"""API surface, exercised against a real in-process corpus."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from evidentia.api.app import create_app
from evidentia.ingestion.embeddings import HashingEmbedder
from evidentia.ingestion.pipeline import IngestionPipeline
from evidentia.retrieval.classifier import QueryClassifier
from evidentia.retrieval.dense import DenseRetriever
from evidentia.retrieval.hybrid import HybridRetriever
from evidentia.retrieval.reranker import NoOpReranker
from evidentia.retrieval.sparse import SparseRetriever
from evidentia.runtime import Runtime
from evidentia.storage.database import ChunkRepository, Database, DocumentRepository
from evidentia.storage.vectorstore import LocalStore

pytestmark = pytest.mark.integration

PAPER = """# Hybrid Retrieval Study

## Abstract

Hybrid retrieval fuses dense and lexical search, reaching Recall@10 of 0.87 on HotpotQA.

## Results

Reranking lifted NDCG@10 to 0.91. The reranker cannot recover missing evidence.
"""


@pytest_asyncio.fixture
async def client(settings: Any, tmp_path: Path) -> AsyncIterator[AsyncClient]:
    """An app wired to an in-memory corpus, bypassing Runtime.create()'s real backends."""
    database = await Database(":memory:").connect()
    store = LocalStore(path=None)
    embedder = HashingEmbedder(dimensions=256)
    chunks = ChunkRepository(database)

    pipeline = IngestionPipeline(
        database=database, vector_store=store, embedder=embedder, llm=None, settings=settings
    )
    await pipeline.ingest_bytes(PAPER.encode(), source_uri="study.md", namespace="ns", suffix=".md")

    runtime = Runtime(
        settings=settings,
        database=database,
        documents=DocumentRepository(database),
        chunks=chunks,
        vector_store=store,
        embedder=embedder,
        reranker=NoOpReranker(),
        retriever=HybridRetriever(
            dense=DenseRetriever(vector_store=store, embedder=embedder),
            sparse=SparseRetriever(chunks=chunks),
            classifier=QueryClassifier(llm=None),
            settings=settings,
        ),
        pipeline=pipeline,
        llm=None,
    )

    app = create_app()
    app.dependency_overrides = {}
    app.router.lifespan_context = _noop_lifespan  # type: ignore[assignment]
    app.state.runtime = runtime

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as async_client:
        yield async_client
    await database.close()


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _noop_lifespan(app: Any) -> AsyncIterator[None]:
    yield


# --------------------------------------------------------------------------- system


async def test_health(client: AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


async def test_ready_reports_backends_and_caveats(client: AsyncClient) -> None:
    response = await client.get("/ready")
    body = response.json()
    assert response.status_code == 200
    assert body["documents"] > 0
    assert body["embedding_backend"] == "hashing"
    assert body["llm_available"] is False
    # Degraded configurations must be visible, not silent.
    assert any("hashing" in note for note in body["notes"])
    assert any("RERANK_BACKEND=none" in note for note in body["notes"])


async def test_namespaces(client: AsyncClient) -> None:
    body = (await client.get("/v1/namespaces")).json()
    assert body[0]["namespace"] == "ns"
    assert body[0]["documents"] == 1
    assert body[0]["chunks"] > 0


# ------------------------------------------------------------------------ documents


async def test_list_documents(client: AsyncClient) -> None:
    body = (await client.get("/v1/documents", params={"namespace": "ns"})).json()
    assert body["total"] == 1
    assert body["documents"][0]["title"] == "Hybrid Retrieval Study"
    assert body["documents"][0]["status"] == "indexed"


async def test_get_document_includes_parent_chunks(client: AsyncClient) -> None:
    listing = (await client.get("/v1/documents", params={"namespace": "ns"})).json()
    document_id = listing["documents"][0]["document_id"]
    body = (await client.get(f"/v1/documents/{document_id}")).json()
    assert body["document"]["document_id"] == document_id
    assert body["chunks"]


async def test_missing_document_is_404(client: AsyncClient) -> None:
    assert (await client.get("/v1/documents/doc_nope")).status_code == 404


async def test_upload_rejects_unsupported_types(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/documents", files={"file": ("corpus.zip", b"data", "application/zip")}
    )
    assert response.status_code == 415


async def test_upload_is_accepted_asynchronously(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/documents",
        params={"namespace": "ns"},
        files={"file": ("new.md", b"# New\n\nSome retrieval content.\n", "text/markdown")},
    )
    assert response.status_code == 202
    assert response.json()["status"] == "queued"


async def test_delete_document(client: AsyncClient) -> None:
    listing = (await client.get("/v1/documents", params={"namespace": "ns"})).json()
    document_id = listing["documents"][0]["document_id"]
    assert (await client.delete(f"/v1/documents/{document_id}")).status_code == 204
    assert (await client.get("/v1/documents", params={"namespace": "ns"})).json()["total"] == 0


# --------------------------------------------------------------------------- search


async def test_search_returns_ranked_evidence(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/search", json={"query": "HotpotQA Recall", "namespace": "ns", "top_k": 5}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["evidence"]
    assert body["debug"] is None
    assert [item["final_rank"] for item in body["evidence"]] == list(
        range(1, len(body["evidence"]) + 1)
    )


async def test_search_debug_exposes_the_rank_trace(client: AsyncClient) -> None:
    """§11/§31: this payload is what the retrieval debugger renders."""
    response = await client.post(
        "/v1/search/debug", json={"query": "HotpotQA Recall", "namespace": "ns", "top_k": 5}
    )
    body = response.json()
    assert body["debug"] is not None
    assert body["debug"]["dense_candidates"] > 0
    assert body["debug"]["classification"] is not None
    top = body["evidence"][0]
    assert "rrf_score" in top
    assert "dense_rank" in top and "sparse_rank" in top


async def test_search_validates_an_empty_query(client: AsyncClient) -> None:
    assert (await client.post("/v1/search", json={"query": ""})).status_code == 422


async def test_search_ablation_flags_reach_the_retriever(client: AsyncClient) -> None:
    body = (
        await client.post(
            "/v1/search/debug",
            json={"query": "HotpotQA", "namespace": "ns", "use_dense": False},
        )
    ).json()
    assert body["debug"]["dense_candidates"] == 0
    assert all(item["dense_rank"] is None for item in body["evidence"])


# ----------------------------------------------------------------------- evaluation


async def test_experiments_endpoint_is_empty_before_any_run(client: AsyncClient) -> None:
    body = (await client.get("/v1/evals/experiments")).json()
    assert body == {"experiments": []}


async def test_experiments_group_metrics_by_run(client: AsyncClient, settings: Any) -> None:
    from evidentia.evals.retrieval import persist_report
    from evidentia.models.evaluation import RetrievalEvalReport, RetrievalMetrics

    report = RetrievalEvalReport(
        eval_run_id="eval_test",
        experiment="dense_only",
        metrics=RetrievalMetrics(questions=10, recall_at={10: 0.9}, mrr=0.7),
    )
    runtime: Runtime = client._transport.app.state.runtime  # type: ignore[attr-defined,union-attr]
    await persist_report(report, database=runtime.database)

    body = (await client.get("/v1/evals/experiments")).json()
    entry = body["experiments"][0]
    assert entry["experiment"] == "dense_only"
    assert entry["metrics"]["recall@10"] == 0.9
    assert entry["metrics"]["mrr"] == 0.7

    single = (await client.get("/v1/evals/eval_test")).json()
    assert single["eval_run_id"] == "eval_test"


async def test_unknown_evaluation_run_is_404(client: AsyncClient) -> None:
    assert (await client.get("/v1/evals/nope")).status_code == 404


# ------------------------------------------------------------------------- research


async def test_research_endpoints_return_501_not_fake_data(client: AsyncClient) -> None:
    """A plausible-looking stub would be indistinguishable from a real report in the UI."""
    response = await client.post("/v1/research", json={"question": "Does X outperform Y?"})
    assert response.status_code == 501
    assert "M2" in response.json()["detail"]

    for path in ("/v1/research/run_1", "/v1/research/run_1/events", "/v1/research/run_1/evidence"):
        assert (await client.get(path)).status_code == 501


async def test_research_event_vocabulary_is_published(client: AsyncClient) -> None:
    body = (await client.get("/v1/research/events/types")).json()
    assert body["implemented"] is False
    assert "research.started" in body["events"]
    assert "research.completed" in body["events"]
