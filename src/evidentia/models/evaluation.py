"""Evaluation contracts (design doc §20, §21).

Gold questions can mark relevance three ways, in increasing order of authoring
convenience:

* `gold_chunks`   — exact chunk ids (stable, because document ids are content-derived)
* `gold_documents`— document ids or source URIs, so any chunk of that document counts
* `gold_snippets` — literal text that a relevant chunk must contain

Snippets exist because hand-authoring chunk ids is impractical: chunk boundaries move
whenever `chunking_version` changes, while the sentence that answers a question does not.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class GoldQuestion(BaseModel):
    """One labelled evaluation record (§20)."""

    id: str
    question: str
    namespace: str = "default"

    gold_answer: str | None = None
    gold_documents: list[str] = Field(default_factory=list)
    gold_chunks: list[str] = Field(default_factory=list)
    gold_snippets: list[str] = Field(default_factory=list)
    required_claims: list[str] = Field(default_factory=list)

    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _has_some_relevance_signal(self) -> GoldQuestion:
        if not (self.gold_chunks or self.gold_documents or self.gold_snippets):
            raise ValueError(
                f"gold question '{self.id}' defines no relevance signal: set at least one of "
                "gold_chunks, gold_documents or gold_snippets"
            )
        return self


class GoldDataset(BaseModel):
    name: str = "gold"
    description: str = ""
    questions: list[GoldQuestion] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.questions)


class QuestionRetrievalScore(BaseModel):
    """Per-question retrieval outcome, kept so failures can be inspected individually."""

    question_id: str
    question: str
    retrieved: list[str] = Field(default_factory=list)
    relevant_found: list[str] = Field(default_factory=list)
    first_relevant_rank: int | None = None
    total_relevant_available: int = 0

    recall_at: dict[int, float] = Field(default_factory=dict)
    precision_at: dict[int, float] = Field(default_factory=dict)
    ndcg_at: dict[int, float] = Field(default_factory=dict)
    reciprocal_rank: float = 0.0

    @property
    def hit(self) -> bool:
        return self.first_relevant_rank is not None


class RetrievalMetrics(BaseModel):
    """Aggregate retrieval quality (§21).

    Recall@10 is the headline: the reranker cannot recover evidence that was never
    retrieved, so everything downstream is capped by it.
    """

    questions: int = 0
    recall_at: dict[int, float] = Field(default_factory=dict)
    precision_at: dict[int, float] = Field(default_factory=dict)
    ndcg_at: dict[int, float] = Field(default_factory=dict)
    mrr: float = 0.0
    hit_rate: float = 0.0

    @property
    def recall_at_10(self) -> float:
        return self.recall_at.get(10, 0.0)

    def meets_gate(self, threshold: float = 0.85) -> bool:
        """The M1 exit gate from §52 Phase 1."""
        return self.recall_at_10 > threshold


class RetrievalEvalReport(BaseModel):
    """A full evaluation run, ready to persist into `evaluation_results`."""

    eval_run_id: str
    experiment: str = "default"
    namespace: str = "default"
    metrics: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    per_question: list[QuestionRetrievalScore] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    latency_ms_p50: float = 0.0
    latency_ms_p95: float = 0.0

    @property
    def failures(self) -> list[QuestionRetrievalScore]:
        """Questions where nothing relevant was retrieved at all."""
        return [score for score in self.per_question if not score.hit]
