from __future__ import annotations

from typing import Any

import pytest

from evidentia.llm import ScriptedLLM
from evidentia.models.retrieval import QueryClassification, QueryIntent
from evidentia.retrieval.classifier import (
    ALLOWED_FILTER_KEYS,
    QueryClassifier,
    classify_heuristically,
    sanitize_filters,
)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Compare Agentic RAG and GraphRAG", QueryIntent.COMPARISON),
        ("What is reciprocal rank fusion?", QueryIntent.DEFINITION),
        ("Recall@10 scores on HotpotQA", QueryIntent.BENCHMARK),
        ("How does the reranker work internally", QueryIntent.METHODOLOGY),
        ("Which studies contradict this finding", QueryIntent.EVIDENCE),
        ("Tell me about retrieval systems", QueryIntent.EXPLORATORY),
    ],
)
def test_intent_detection(query: str, expected: QueryIntent) -> None:
    assert classify_heuristically(query).intent is expected


def test_benchmark_query_is_keyword_heavy() -> None:
    """§10: 'Results for Agentic RAG on HotpotQA 2025' -> lexical emphasis."""
    classification = classify_heuristically("Results for Agentic RAG on HotpotQA Recall@10 2025")
    assert classification.keyword_specificity > 0.5
    assert classification.lexical_weight > classification.dense_weight


def test_conceptual_query_is_semantically_complex() -> None:
    """§10: 'What approaches improve retrieval reasoning?' -> dense emphasis."""
    classification = classify_heuristically(
        "What approaches might improve retrieval reasoning across long documents "
        "and how do they compare to simpler baselines"
    )
    assert classification.semantic_complexity > 0.5
    assert classification.dense_weight > classification.lexical_weight


def test_section_preference_is_extracted() -> None:
    assert "results" in classify_heuristically("show me the results table").preferred_sections
    assert "limitations" in classify_heuristically("what limitations were noted").preferred_sections


def test_year_becomes_an_equality_filter() -> None:
    classification = classify_heuristically("benchmarks published in 2024")
    assert classification.metadata_filters == {"publication_year": 2024}


def test_since_becomes_a_lower_bound() -> None:
    classification = classify_heuristically("papers since 2024 on agentic retrieval")
    assert classification.metadata_filters == {"publication_year": {"$gte": 2024}}


def test_before_becomes_an_upper_bound() -> None:
    classification = classify_heuristically("work published before 2020")
    assert classification.metadata_filters == {"publication_year": {"$lte": 2020}}


def test_multi_hop_is_flagged() -> None:
    classification = classify_heuristically("Does X outperform Y and what are the tradeoffs")
    assert classification.requires_multi_hop


def test_classification_is_deterministic() -> None:
    query = "Compare hybrid and dense retrieval on HotpotQA since 2024"
    assert classify_heuristically(query) == classify_heuristically(query)


def test_sanitize_drops_unindexed_keys() -> None:
    filters = {"publication_year": 2026, "invented_field": "x", "datasets": ["HotpotQA"]}
    assert sanitize_filters(filters) == {"publication_year": 2026, "datasets": ["HotpotQA"]}
    assert "invented_field" not in ALLOWED_FILTER_KEYS


async def test_classifier_uses_the_llm_when_available() -> None:
    expected = QueryClassification(
        intent=QueryIntent.BENCHMARK,
        keyword_specificity=0.9,
        semantic_complexity=0.2,
        preferred_sections=["results"],
        metadata_filters={"datasets": ["HotpotQA"]},
    )
    llm = ScriptedLLM([expected])
    result = await QueryClassifier(llm=llm).classify("Recall@10 on HotpotQA")

    assert result.intent is QueryIntent.BENCHMARK
    assert llm.calls[0]["node"] == "query_classification"


async def test_llm_hallucinated_filter_keys_are_dropped() -> None:
    """A key the vector store does not index would silently zero out recall."""
    llm = ScriptedLLM(
        [QueryClassification(metadata_filters={"datasets": ["HotpotQA"], "vibes": "good"})]
    )
    result = await QueryClassifier(llm=llm).classify("anything")
    assert result.metadata_filters == {"datasets": ["HotpotQA"]}


async def test_llm_failure_falls_back_to_heuristics() -> None:
    class ExplodingLLM(ScriptedLLM):
        async def parse(self, schema: Any, **kwargs: Any) -> Any:
            raise RuntimeError("model down")

    result = await QueryClassifier(llm=ExplodingLLM()).classify("Recall@10 on HotpotQA")
    assert result.intent is QueryIntent.BENCHMARK


async def test_no_llm_uses_heuristics() -> None:
    result = await QueryClassifier(llm=None).classify("What is agentic RAG?")
    assert result.intent is QueryIntent.DEFINITION


def test_a_fraction_is_not_read_as_a_year() -> None:
    """Regression: "1/2000 in UK have abnormal PrP positivity" produced
    publication_year=2000, which matched nothing and zeroed out dense retrieval."""
    assert (
        classify_heuristically("1/2000 in UK have abnormal PrP positivity.").metadata_filters == {}
    )
    assert classify_heuristically("a ratio of 1/2019 was observed").metadata_filters == {}
    assert classify_heuristically("accuracy rose to 0.2024 overall").metadata_filters == {}


def test_a_real_year_is_still_detected() -> None:
    assert classify_heuristically("benchmarks published in 2024").metadata_filters == {
        "publication_year": 2024
    }
