"""Retrieval evaluation (design doc §21 Layer 1).

Runs a gold dataset through the hybrid retriever and reports Recall@K, Precision@K,
NDCG@K, MRR and hit rate. Recall@10 is the headline metric and the M1 exit gate,
because the reranker cannot recover evidence that retrieval never surfaced.

**Granularity.** A question labelled with `gold_chunks` / `gold_snippets` is scored at
chunk granularity. A question labelled only with `gold_documents` is scored at *document*
granularity — retrieved chunks are collapsed to their documents first. Scoring
document-level labels against chunk ids would divide by every chunk in the document and
report a meaninglessly low recall.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from evidentia.config import Settings, get_settings
from evidentia.evals.metrics import (
    first_relevant_rank as _first_relevant_rank,
)
from evidentia.evals.metrics import (
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evidentia.models.evaluation import (
    GoldDataset,
    GoldQuestion,
    QuestionRetrievalScore,
    RetrievalEvalReport,
    RetrievalMetrics,
)
from evidentia.observability import get_logger
from evidentia.retrieval.hybrid import HybridRetriever
from evidentia.storage.database import ChunkRepository, DocumentRepository

logger = get_logger(__name__)

DEFAULT_K_VALUES = (1, 5, 10, 20)


class UnresolvableGoldError(ValueError):
    """No gold label in the dataset resolved against the corpus.

    Reported as an error rather than a score of zero: every metric would read 0.0, which
    looks like a retrieval result and is actually a configuration fault — usually the
    wrong namespace, or a corpus that was never ingested.
    """


@dataclass(slots=True)
class _Labels:
    relevant: set[str]
    granularity: str


class RetrievalEvaluator:
    """Scores a retriever against a gold dataset."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.documents = documents
        self.chunks = chunks
        self.settings = settings or get_settings()

    async def _labels(self, question: GoldQuestion, *, namespace: str) -> _Labels:
        relevant: set[str] = set(question.gold_chunks)

        for snippet in question.gold_snippets:
            matches = await self.chunks.find_containing(snippet, namespace=namespace)
            if not matches:
                logger.warning(
                    "gold_snippet_unmatched",
                    question_id=question.id,
                    snippet=snippet[:80],
                )
            relevant.update(matches)

        if relevant:
            return _Labels(relevant=relevant, granularity="chunk")

        resolved = await self.documents.resolve_references(
            question.gold_documents, namespace=namespace
        )
        missing = set(question.gold_documents) - set(resolved)
        if missing:
            logger.warning(
                "gold_document_unresolved", question_id=question.id, references=sorted(missing)
            )
        return _Labels(relevant=set(resolved.values()), granularity="document")

    async def evaluate(
        self,
        dataset: GoldDataset,
        *,
        namespace: str | None = None,
        k_values: tuple[int, ...] = DEFAULT_K_VALUES,
        experiment: str = "default",
        eval_run_id: str | None = None,
        **retrieval_flags: Any,
    ) -> RetrievalEvalReport:
        namespace = namespace or self.settings.default_namespace
        top_k = max(k_values)
        scores: list[QuestionRetrievalScore] = []
        latencies: list[float] = []

        for question in dataset.questions:
            question_namespace = (
                question.namespace if question.namespace != "default" else namespace
            )
            labels = await self._labels(question, namespace=question_namespace)

            started = time.perf_counter()
            result = await self.retriever.search(
                question.question,
                namespace=question_namespace,
                top_k=top_k,
                **retrieval_flags,
            )
            latencies.append((time.perf_counter() - started) * 1000)

            retrieved = result.chunk_ids
            if labels.granularity == "document":
                document_map = await self.chunks.document_ids_for(retrieved)
                seen: set[str] = set()
                collapsed: list[str] = []
                for chunk_id in retrieved:
                    document_id = document_map.get(chunk_id)
                    if document_id is not None and document_id not in seen:
                        seen.add(document_id)
                        collapsed.append(document_id)
                retrieved = collapsed

            scores.append(
                QuestionRetrievalScore(
                    question_id=question.id,
                    question=question.question,
                    retrieved=retrieved,
                    relevant_found=[item for item in retrieved if item in labels.relevant],
                    first_relevant_rank=_first_relevant_rank(retrieved, labels.relevant),
                    total_relevant_available=len(labels.relevant),
                    recall_at={k: recall_at_k(retrieved, labels.relevant, k) for k in k_values},
                    precision_at={
                        k: precision_at_k(retrieved, labels.relevant, k) for k in k_values
                    },
                    ndcg_at={k: ndcg_at_k(retrieved, labels.relevant, k) for k in k_values},
                    reciprocal_rank=reciprocal_rank(retrieved, labels.relevant),
                )
            )

        labelled = sum(score.total_relevant_available for score in scores)
        if scores and labelled == 0:
            raise UnresolvableGoldError(
                f"none of the {len(scores)} gold questions resolved a single relevant "
                f"document or chunk in namespace '{namespace}'. Every metric would be "
                "0.0. Check that the corpus is ingested into this namespace and that "
                "gold_documents match the ingested source URIs."
            )

        unlabelled = [score.question_id for score in scores if score.total_relevant_available == 0]
        if unlabelled:
            logger.warning(
                "gold_questions_without_labels",
                count=len(unlabelled),
                total=len(scores),
                examples=unlabelled[:5],
            )

        metrics = RetrievalMetrics(
            questions=len(scores),
            recall_at={k: mean([score.recall_at[k] for score in scores]) for k in k_values},
            precision_at={k: mean([score.precision_at[k] for score in scores]) for k in k_values},
            ndcg_at={k: mean([score.ndcg_at[k] for score in scores]) for k in k_values},
            mrr=mean([score.reciprocal_rank for score in scores]),
            hit_rate=mean([1.0 if score.hit else 0.0 for score in scores]),
        )

        report = RetrievalEvalReport(
            eval_run_id=eval_run_id or f"eval_{uuid.uuid4().hex[:12]}",
            experiment=experiment,
            namespace=namespace,
            metrics=metrics,
            per_question=scores,
            config={
                "embedding_model": self.settings.active_embedding_model,
                "embedding_version": self.settings.embedding_version,
                "chunking_version": self.settings.chunking_version,
                "rerank_backend": self.settings.rerank_backend,
                "vector_backend": self.settings.vector_backend,
                "rrf_k": self.settings.rrf_k,
                "dense_top_k": self.settings.dense_top_k,
                "sparse_top_k": self.settings.sparse_top_k,
                **retrieval_flags,
            },
            latency_ms_p50=percentile(latencies, 0.5),
            latency_ms_p95=percentile(latencies, 0.95),
        )
        logger.info(
            "retrieval_eval_complete",
            experiment=experiment,
            questions=metrics.questions,
            recall_at_10=round(metrics.recall_at_10, 4),
            mrr=round(metrics.mrr, 4),
            gate_passed=metrics.meets_gate(),
        )
        return report


async def persist_report(report: RetrievalEvalReport, *, database: Any) -> None:
    """Write aggregate metrics into `evaluation_results` for the §32 dashboard."""
    rows = [
        (
            f"{report.eval_run_id}:{metric}",
            report.eval_run_id,
            "retrieval",
            report.experiment,
            None,
            metric,
            value,
            None,
        )
        for metric, value in _flatten(report.metrics)
    ]
    async with database.transaction() as connection:
        await connection.executemany(
            "INSERT OR REPLACE INTO evaluation_results ("
            "result_id, eval_run_id, suite, experiment, question_id, metric, value, details_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def _flatten(metrics: RetrievalMetrics) -> list[tuple[str, float]]:
    flat: list[tuple[str, float]] = [("mrr", metrics.mrr), ("hit_rate", metrics.hit_rate)]
    for name, values in (
        ("recall", metrics.recall_at),
        ("precision", metrics.precision_at),
        ("ndcg", metrics.ndcg_at),
    ):
        flat.extend((f"{name}@{k}", value) for k, value in values.items())
    return flat
