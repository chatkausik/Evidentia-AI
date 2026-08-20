from __future__ import annotations

from evidentia.ingestion.tokens import count_tokens, split_sentences, truncate_to_tokens


def test_count_tokens_is_zero_for_empty() -> None:
    assert count_tokens("") == 0


def test_count_tokens_grows_with_text() -> None:
    short = count_tokens("Agentic RAG")
    long = count_tokens("Agentic RAG improves multi-hop reasoning over conventional RAG.")
    assert 0 < short < long


def test_truncate_respects_the_ceiling() -> None:
    text = "token " * 500
    truncated = truncate_to_tokens(text, 25)
    assert count_tokens(truncated) <= 25
    assert text.startswith(truncated[: len(truncated) - 1])


def test_truncate_is_a_noop_when_under_the_ceiling() -> None:
    assert truncate_to_tokens("short text", 1000) == "short text"


def test_split_sentences_basic() -> None:
    text = "Agentic RAG improves recall. It also increases latency. Tradeoffs matter."
    assert split_sentences(text) == [
        "Agentic RAG improves recall.",
        "It also increases latency.",
        "Tradeoffs matter.",
    ]


def test_split_sentences_keeps_abbreviations_intact() -> None:
    text = "We evaluate on HotpotQA, e.g. multi-hop QA. Results follow."
    sentences = split_sentences(text)
    assert sentences == ["We evaluate on HotpotQA, e.g. multi-hop QA.", "Results follow."]


def test_split_sentences_keeps_decimals_intact() -> None:
    text = "The model reached 82.4 Recall@10. That beat the baseline."
    sentences = split_sentences(text)
    assert sentences[0] == "The model reached 82.4 Recall@10."
    assert len(sentences) == 2


def test_split_sentences_handles_citation_markers() -> None:
    text = "Prior work explored this (Lewis et al. 2020). We extend it."
    assert len(split_sentences(text)) == 2


def test_split_sentences_empty() -> None:
    assert split_sentences("   ") == []
