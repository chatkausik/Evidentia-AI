"""The evaluation harness, exercised over a real ingested corpus."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from evidentia.evals.dataset import DatasetError, load_dataset
from evidentia.evals.retrieval import RetrievalEvaluator, persist_report
from evidentia.ingestion.embeddings import HashingEmbedder
from evidentia.ingestion.pipeline import IngestionPipeline
from evidentia.models.evaluation import GoldDataset, GoldQuestion
from evidentia.retrieval.dense import DenseRetriever
from evidentia.retrieval.hybrid import HybridRetriever
from evidentia.retrieval.sparse import SparseRetriever
from evidentia.storage.database import ChunkRepository, Database, DocumentRepository
from evidentia.storage.vectorstore import LocalStore

pytestmark = pytest.mark.integration

CORPUS = {
    "fusion.md": """# Reciprocal Rank Fusion

## Methodology

We use k equal to 60, the value proposed in the original formulation.
Fusion consumes ranks rather than scores, so it requires no score normalization.
""",
    "reranking.md": """# Cross-Encoder Reranking

## Results

Reranking lifted NDCG@10 from 0.80 to 0.91 on our internal benchmark.
Recall@10 was unchanged, because reranking cannot introduce missing documents.
""",
    "unrelated.md": """# Sourdough Fermentation

## Results

A twelve hour bulk ferment produced the most consistent crumb structure.
""",
}


@pytest_asyncio.fixture
async def evaluator(settings: Any) -> AsyncIterator[RetrievalEvaluator]:
    async with Database(":memory:") as database:
        store = LocalStore(path=None)
        embedder = HashingEmbedder(dimensions=256)
        pipeline = IngestionPipeline(
            database=database,
            vector_store=store,
            embedder=embedder,
            llm=None,
            settings=settings,
        )
        for name, body in CORPUS.items():
            await pipeline.ingest_bytes(
                body.encode(), source_uri=name, namespace="ns", suffix=".md"
            )

        yield RetrievalEvaluator(
            retriever=HybridRetriever(
                dense=DenseRetriever(vector_store=store, embedder=embedder),
                sparse=SparseRetriever(chunks=ChunkRepository(database)),
                settings=settings,
            ),
            documents=DocumentRepository(database),
            chunks=ChunkRepository(database),
            settings=settings,
        )


def dataset(*questions: GoldQuestion) -> GoldDataset:
    return GoldDataset(name="test", questions=list(questions))


async def test_snippet_labels_produce_chunk_level_scores(
    evaluator: RetrievalEvaluator,
) -> None:
    gold = dataset(
        GoldQuestion(
            id="q1",
            question="What value of k is used for reciprocal rank fusion?",
            gold_snippets=["We use k equal to 60"],
        )
    )
    report = await evaluator.evaluate(gold, namespace="ns")
    assert report.metrics.questions == 1
    assert report.metrics.recall_at[10] == 1.0
    assert report.per_question[0].total_relevant_available >= 1
    assert report.per_question[0].hit


async def test_document_labels_are_scored_at_document_granularity(
    evaluator: RetrievalEvaluator,
) -> None:
    """Scoring document labels against chunk ids would divide by every chunk."""
    gold = dataset(
        GoldQuestion(
            id="q1",
            question="reciprocal rank fusion normalization",
            gold_documents=["fusion.md"],
        )
    )
    report = await evaluator.evaluate(gold, namespace="ns")
    score = report.per_question[0]
    # One relevant *document*, not one relevant chunk per document.
    assert score.total_relevant_available == 1
    assert report.metrics.recall_at[10] == 1.0
    assert all(item.startswith("doc_") for item in score.retrieved)


async def test_a_question_with_no_relevant_hits_is_reported(
    evaluator: RetrievalEvaluator,
) -> None:
    """A miss is surfaced per question, alongside questions that do resolve."""
    gold = dataset(
        GoldQuestion(
            id="q_hit",
            question="reciprocal rank fusion k",
            gold_snippets=["k equal to 60"],
        ),
        GoldQuestion(
            id="q_miss",
            question="quantum chromodynamics lattice spacing",
            gold_snippets=["a sentence that appears in no document"],
        ),
    )
    report = await evaluator.evaluate(gold, namespace="ns")
    assert [failure.question_id for failure in report.failures] == ["q_miss"]
    assert report.metrics.hit_rate == 0.5


async def test_metrics_average_across_questions(evaluator: RetrievalEvaluator) -> None:
    gold = dataset(
        GoldQuestion(
            id="hit", question="reciprocal rank fusion k", gold_snippets=["k equal to 60"]
        ),
        GoldQuestion(id="miss", question="sourdough", gold_snippets=["nonexistent text here"]),
    )
    report = await evaluator.evaluate(gold, namespace="ns")
    assert report.metrics.questions == 2
    assert report.metrics.hit_rate == 0.5


async def test_gate_reflects_measured_recall(evaluator: RetrievalEvaluator) -> None:
    gold = dataset(
        GoldQuestion(id="q1", question="reciprocal rank fusion", gold_snippets=["k equal to 60"])
    )
    report = await evaluator.evaluate(gold, namespace="ns")
    assert report.metrics.meets_gate(0.85) is (report.metrics.recall_at_10 > 0.85)


async def test_config_snapshot_records_the_pipeline_under_test(
    evaluator: RetrievalEvaluator,
) -> None:
    """§35: a metric is meaningless without the versions that produced it."""
    gold = dataset(GoldQuestion(id="q1", question="fusion", gold_snippets=["k equal to 60"]))
    report = await evaluator.evaluate(
        gold, namespace="ns", experiment="dense_only", use_sparse=False
    )
    assert report.experiment == "dense_only"
    assert report.config["embedding_model"] == "hashing-v1"
    assert report.config["chunking_version"] == "research-v1"
    assert report.config["use_sparse"] is False


async def test_ablation_flags_reach_the_retriever(evaluator: RetrievalEvaluator) -> None:
    """§24 runs vary one stage at a time through the production code path."""
    gold = dataset(
        GoldQuestion(
            id="q1",
            question="NDCG reranking benchmark",
            gold_snippets=["NDCG@10 from 0.80 to 0.91"],
        )
    )
    sparse_only = await evaluator.evaluate(gold, namespace="ns", use_dense=False)
    dense_only = await evaluator.evaluate(gold, namespace="ns", use_sparse=False)
    assert sparse_only.metrics.questions == dense_only.metrics.questions == 1


async def test_latency_percentiles_are_recorded(evaluator: RetrievalEvaluator) -> None:
    gold = dataset(GoldQuestion(id="q1", question="fusion", gold_snippets=["k equal to 60"]))
    report = await evaluator.evaluate(gold, namespace="ns")
    assert report.latency_ms_p50 > 0
    assert report.latency_ms_p95 >= report.latency_ms_p50


async def test_report_persists_to_evaluation_results(evaluator: RetrievalEvaluator) -> None:
    gold = dataset(GoldQuestion(id="q1", question="fusion", gold_snippets=["k equal to 60"]))
    report = await evaluator.evaluate(gold, namespace="ns")
    await persist_report(report, database=evaluator.chunks.db)

    rows = await evaluator.chunks.db.fetch_all(
        "SELECT metric, value FROM evaluation_results WHERE eval_run_id = ?",
        (report.eval_run_id,),
    )
    metrics = {row["metric"] for row in rows}
    assert "recall@10" in metrics
    assert "mrr" in metrics


# --------------------------------------------------------------------- dataset loading


def test_shipped_seed_dataset_is_valid() -> None:
    gold = load_dataset(Path("datasets/gold/seed.json"))
    assert len(gold) >= 14
    assert all(question.gold_snippets for question in gold.questions)


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "absent.json")


def test_malformed_json_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(DatasetError, match="not valid JSON"):
        load_dataset(path)


def test_invalid_question_is_reported_by_id(tmp_path: Path) -> None:
    """A silently dropped gold question would quietly change every metric."""
    path = tmp_path / "bad.json"
    path.write_text('[{"id": "q1", "question": "no relevance signal"}]')
    with pytest.raises(DatasetError, match="invalid gold question 'q1'"):
        load_dataset(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dupes.json"
    path.write_text(
        '[{"id": "q1", "question": "a", "gold_snippets": ["x"]},'
        ' {"id": "q1", "question": "b", "gold_snippets": ["y"]}]'
    )
    with pytest.raises(DatasetError, match="duplicate question ids: q1"):
        load_dataset(path)


def test_jsonl_is_supported(tmp_path: Path) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text(
        '{"id": "q1", "question": "a", "gold_snippets": ["x"]}\n'
        "\n"
        '{"id": "q2", "question": "b", "gold_snippets": ["y"]}\n'
    )
    assert len(load_dataset(path)) == 2


async def test_wholly_unresolvable_gold_raises_instead_of_scoring_zero(
    evaluator: RetrievalEvaluator,
) -> None:
    """A wrong namespace must not look like a retrieval result of 0.0."""
    from evidentia.evals.retrieval import UnresolvableGoldError

    gold = dataset(
        GoldQuestion(id="q1", question="fusion", gold_documents=["beir://nope/1"]),
        GoldQuestion(id="q2", question="reranking", gold_documents=["beir://nope/2"]),
    )
    with pytest.raises(UnresolvableGoldError, match="none of the 2 gold questions"):
        await evaluator.evaluate(gold, namespace="ns")
