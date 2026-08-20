from __future__ import annotations

import pytest

from evidentia.models.retrieval import QueryClassification, QueryIntent, RankedEvidence
from evidentia.retrieval.fusion import DEFAULT_K, rank_positions, reciprocal_rank_fusion


def test_rrf_matches_the_formula_by_hand() -> None:
    """§9: RRF(d) = Σ 1 / (k + rank_i(d)), k = 60."""
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60))
    expected = 1 / 61 + 1 / 62
    assert fused["a"] == pytest.approx(expected)
    assert fused["b"] == pytest.approx(expected)


def test_default_k_is_sixty() -> None:
    assert DEFAULT_K == 60


def test_agreement_across_both_lists_outranks_a_single_first_place() -> None:
    """The core reason to fuse: consensus beats one retriever's confidence."""
    fused = reciprocal_rank_fusion([["solo", "agreed"], ["agreed", "other"]])
    assert fused[0][0] == "agreed"


def test_ranking_is_descending_by_score() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["a", "c", "d"]])
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)


def test_all_ids_from_every_set_survive() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["c"], ["d"]]))
    assert set(fused) == {"a", "b", "c", "d"}


def test_weights_shift_the_balance() -> None:
    """§10: a keyword-heavy query should let the lexical list win.

    Both candidates are exclusive to one leg and sit at the same rank, so weighting is
    the only thing that can separate them.
    """
    dense = ["dense_only"]
    sparse = ["sparse_only"]
    lexical_heavy = reciprocal_rank_fusion([dense, sparse], weights=[0.2, 0.8])
    dense_heavy = reciprocal_rank_fusion([dense, sparse], weights=[0.8, 0.2])
    assert lexical_heavy[0][0] == "sparse_only"
    assert dense_heavy[0][0] == "dense_only"


def test_consensus_outweighs_a_heavily_weighted_single_leg() -> None:
    """A chunk both retrievers found still beats one leg's exclusive top hit."""
    fused = reciprocal_rank_fusion(
        [["dense_only", "shared"], ["sparse_only", "shared"]], weights=[0.2, 0.8]
    )
    assert fused[0][0] == "shared"


def test_mismatched_weights_are_rejected() -> None:
    with pytest.raises(ValueError, match="weights has 1 entries"):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])


def test_non_positive_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank_fusion([["a"]], k=0)


def test_empty_inputs() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_fusion_is_deterministic_for_ties() -> None:
    """Ablations compare runs; identical inputs must give identical output."""
    sets = [["a", "b", "c"], ["c", "b", "a"]]
    assert reciprocal_rank_fusion(sets) == reciprocal_rank_fusion(sets)


def test_rank_positions_are_one_based() -> None:
    assert rank_positions(["a", "b", "c"]) == {"a": 1, "b": 2, "c": 3}


# ------------------------------------------------------------------- classification


def test_keyword_heavy_query_favours_the_lexical_leg() -> None:
    classification = QueryClassification(
        intent=QueryIntent.BENCHMARK, keyword_specificity=0.9, semantic_complexity=0.2
    )
    assert classification.lexical_weight > classification.dense_weight


def test_semantic_query_favours_the_dense_leg() -> None:
    classification = QueryClassification(
        intent=QueryIntent.EXPLORATORY, keyword_specificity=0.1, semantic_complexity=0.9
    )
    assert classification.dense_weight > classification.lexical_weight


def test_weights_stay_within_bounds_and_sum_to_one() -> None:
    for specificity in (0.0, 0.5, 1.0):
        for complexity in (0.0, 0.5, 1.0):
            classification = QueryClassification(
                keyword_specificity=specificity, semantic_complexity=complexity
            )
            assert 0.2 <= classification.lexical_weight <= 0.8
            assert classification.lexical_weight + classification.dense_weight == pytest.approx(1.0)


def test_default_classification_is_balanced() -> None:
    classification = QueryClassification()
    assert classification.lexical_weight == pytest.approx(0.5)


# ---------------------------------------------------------------- ranked evidence


def test_retrieved_by_reports_the_originating_legs() -> None:
    assert RankedEvidence(chunk_id="a", dense_rank=1, sparse_rank=2).retrieved_by == "both"
    assert RankedEvidence(chunk_id="a", dense_rank=1).retrieved_by == "dense"
    assert RankedEvidence(chunk_id="a", sparse_rank=1).retrieved_by == "sparse"


def test_score_prefers_the_reranker_when_present() -> None:
    assert RankedEvidence(chunk_id="a", rrf_score=0.1, rerank_score=0.9).score == 0.9
    assert RankedEvidence(chunk_id="a", rrf_score=0.1).score == 0.1
