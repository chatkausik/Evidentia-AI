"""Metrics are checked against hand-computed values — the suite that grades the system
must itself be verifiable."""

from __future__ import annotations

import math

import pytest

from evidentia.evals.metrics import (
    dcg_at_k,
    first_relevant_rank,
    hit_rate,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evidentia.models.evaluation import GoldQuestion, RetrievalMetrics

RETRIEVED = ["a", "b", "c", "d", "e"]
RELEVANT = {"b", "e", "z"}  # "z" is relevant but never retrieved


def test_recall_counts_against_all_relevant_items() -> None:
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RETRIEVED, RELEVANT, 1) == 0.0


def test_recall_is_zero_when_nothing_is_labelled_relevant() -> None:
    assert recall_at_k(RETRIEVED, set(), 10) == 0.0


def test_precision_divides_by_k_not_by_result_count() -> None:
    assert precision_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 5)
    assert precision_at_k(["b"], RELEVANT, 10) == pytest.approx(1 / 10)
    assert precision_at_k(RETRIEVED, RELEVANT, 0) == 0.0


def test_first_relevant_rank_is_one_based() -> None:
    assert first_relevant_rank(RETRIEVED, RELEVANT) == 2
    assert first_relevant_rank(["x", "y"], RELEVANT) is None


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RETRIEVED, RELEVANT) == pytest.approx(0.5)
    assert reciprocal_rank(["b"], RELEVANT) == 1.0
    assert reciprocal_rank(["x"], RELEVANT) == 0.0


def test_dcg_matches_the_formula() -> None:
    """Relevant at ranks 2 and 5 -> 1/log2(3) + 1/log2(6)."""
    expected = 1 / math.log2(3) + 1 / math.log2(6)
    assert dcg_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(expected)


def test_ndcg_is_one_for_a_perfect_ranking() -> None:
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)


def test_ndcg_penalizes_a_worse_ordering() -> None:
    good = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
    bad = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
    assert good == pytest.approx(1.0)
    assert bad < good


def test_ndcg_ideal_accounts_for_unretrievable_relevant_items() -> None:
    """With 3 relevant items but k=2, the ideal DCG uses only the top 2 slots."""
    value = ndcg_at_k(["b", "e"], RELEVANT, 2)
    assert value == pytest.approx(1.0)


def test_ndcg_is_zero_without_relevance() -> None:
    assert ndcg_at_k(RETRIEVED, set(), 5) == 0.0


def test_hit_rate_is_binary() -> None:
    assert hit_rate(RETRIEVED, RELEVANT, 5) == 1.0
    assert hit_rate(RETRIEVED, RELEVANT, 1) == 0.0


def test_percentile_uses_nearest_rank() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert percentile(values, 0.5) == 5.0
    assert percentile(values, 0.95) == 10.0
    assert percentile([], 0.5) == 0.0
    assert percentile([42.0], 0.99) == 42.0


def test_mean() -> None:
    assert mean([1.0, 2.0, 3.0]) == 2.0
    assert mean([]) == 0.0


# --------------------------------------------------------------------- gold contracts


def test_gold_question_requires_a_relevance_signal() -> None:
    with pytest.raises(ValueError, match="defines no relevance signal"):
        GoldQuestion(id="q1", question="What is RAG?")


@pytest.mark.parametrize(
    "signal",
    [{"gold_chunks": ["c1"]}, {"gold_documents": ["d1"]}, {"gold_snippets": ["some text"]}],
)
def test_any_single_relevance_signal_is_enough(signal: dict[str, list[str]]) -> None:
    assert GoldQuestion(id="q1", question="What is RAG?", **signal)


def test_gate_is_strictly_above_the_threshold() -> None:
    """§52 Phase 1: Recall@10 > 85%."""
    assert RetrievalMetrics(recall_at={10: 0.86}).meets_gate() is True
    assert RetrievalMetrics(recall_at={10: 0.85}).meets_gate() is False
    assert RetrievalMetrics().meets_gate() is False
