from __future__ import annotations

from typing import Any

from evidentia.llm import ScriptedLLM
from evidentia.observability import CircuitBreaker
from evidentia.retrieval.classifier import QueryClassifier


def test_starts_closed() -> None:
    breaker = CircuitBreaker("t")
    assert breaker.state == "closed"
    assert breaker.allow() is True


def test_opens_after_the_threshold() -> None:
    breaker = CircuitBreaker("t", failure_threshold=3)
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow() is False


def test_success_resets_the_failure_run() -> None:
    """Only *consecutive* failures trip the breaker."""
    breaker = CircuitBreaker("t", failure_threshold=3)
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.allow() is True


def test_half_opens_after_the_cooldown() -> None:
    breaker = CircuitBreaker("t", failure_threshold=1, reset_after_seconds=0.0)
    breaker.record_failure()
    assert breaker.state == "half_open"
    assert breaker.allow() is True


def test_success_after_recovery_closes_it() -> None:
    breaker = CircuitBreaker("t", failure_threshold=1, reset_after_seconds=0.0)
    breaker.record_failure()
    breaker.record_success()
    assert breaker.state == "closed"


def test_reset_clears_state() -> None:
    breaker = CircuitBreaker("t", failure_threshold=1)
    breaker.record_failure()
    breaker.reset()
    assert breaker.state == "closed"


# ------------------------------------------------------- classifier integration


class CountingFailureLLM(ScriptedLLM):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    async def parse(self, schema: Any, **kwargs: Any) -> Any:
        self.attempts += 1
        raise RuntimeError("credit balance too low")


async def test_classifier_stops_calling_a_dead_model() -> None:
    """The bug this exists for: 300 queries must not mean 300 doomed round-trips."""
    llm = CountingFailureLLM()
    classifier = QueryClassifier(
        llm=llm, breaker=CircuitBreaker("test", failure_threshold=3, reset_after_seconds=300)
    )

    for _ in range(50):
        result = await classifier.classify("Recall@10 on HotpotQA")
        assert result is not None  # heuristics still answer every query

    assert llm.attempts == 3, f"kept calling a dead dependency ({llm.attempts} attempts)"


async def test_classifier_recovers_when_the_model_returns() -> None:
    from evidentia.models.retrieval import QueryClassification, QueryIntent

    class FlakyLLM(ScriptedLLM):
        def __init__(self) -> None:
            super().__init__()
            self.healthy = False

        async def parse(self, schema: Any, **kwargs: Any) -> Any:
            if not self.healthy:
                raise RuntimeError("down")
            return QueryClassification(intent=QueryIntent.BENCHMARK)

    llm = FlakyLLM()
    classifier = QueryClassifier(
        llm=llm, breaker=CircuitBreaker("test", failure_threshold=2, reset_after_seconds=0.0)
    )

    await classifier.classify("q")
    await classifier.classify("q")
    llm.healthy = True
    result = await classifier.classify("q")
    assert result.intent is QueryIntent.BENCHMARK
    assert classifier.breaker.state == "closed"


async def test_healthy_model_is_never_short_circuited() -> None:
    from evidentia.models.retrieval import QueryClassification, QueryIntent

    llm = ScriptedLLM([QueryClassification(intent=QueryIntent.BENCHMARK) for _ in range(10)])
    classifier = QueryClassifier(llm=llm, breaker=CircuitBreaker("test", failure_threshold=2))
    for _ in range(10):
        assert (await classifier.classify("q")).intent is QueryIntent.BENCHMARK
    assert len(llm.calls) == 10


async def test_metadata_extraction_breaker_short_circuits(settings: Any) -> None:
    from evidentia.ingestion.metadata import extract_metadata
    from evidentia.ingestion.parser import parse_document

    document = parse_document(b"# Title\n\nSome body text here.\n", source_uri="d.md")
    llm = CountingFailureLLM()
    breaker = CircuitBreaker("meta", failure_threshold=2, reset_after_seconds=300)

    for _ in range(20):
        metadata = await extract_metadata(document, llm=llm, breaker=breaker)
        assert metadata.extraction_confidence == 0.0

    assert llm.attempts == 2
