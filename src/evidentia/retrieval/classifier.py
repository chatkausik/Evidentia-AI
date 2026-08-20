"""Query classification (design doc §10).

Classification runs *before* retrieval and shapes it: a keyword-heavy benchmark lookup
should lean lexical, an open conceptual question should lean dense, and both should
narrow the candidate pool with metadata filters where the query implies them.

There is no universally optimal semantic/lexical balance — §10 is explicit that the
weights must be evaluated against workload-specific relevance labels, which is what the
§24 ablation runner is for.
"""

from __future__ import annotations

import re

from evidentia.llm import StructuredLLM
from evidentia.models.retrieval import QueryClassification, QueryIntent
from evidentia.observability import CircuitBreaker, get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You classify research queries to configure a hybrid retrieval engine.

- `keyword_specificity` is high when the query names exact artifacts a lexical index can \
match verbatim: metric names, dataset names, model names, years, numbers.
- `semantic_complexity` is high when the query is conceptual, comparative or \
open-ended and needs paraphrase matching.
- These are independent axes; a query can be high on both.
- `preferred_sections` uses research-paper section names (abstract, methodology, \
results, limitations, ...) and only when the query clearly targets one.
- `metadata_filters` uses only these keys: publication_year, datasets, methods, topics, \
authors, document_type. Emit a filter only when the query states it explicitly. \
Comparison operators are $gte/$lte/$gt/$lt/$in."""

# --- heuristic fallback signals ------------------------------------------------------

_BENCHMARK_HINTS = re.compile(
    r"\b(recall@\d+|ndcg@?\d*|mrr|precision@\d+|f1|accuracy|bleu|rouge|score[sd]?|"
    r"benchmark|sota|state[- ]of[- ]the[- ]art|\d+\.\d+)\b",
    re.I,
)
_COMPARISON_HINTS = re.compile(
    r"\b(compare|versus|vs\.?|outperform|better than|difference)\b", re.I
)
_DEFINITION_HINTS = re.compile(r"\b(what is|what are|define|definition of|meaning of)\b", re.I)
_METHOD_HINTS = re.compile(
    r"\b(how does|how do|method|approach|architecture|implement|algorithm)\b", re.I
)
_MULTI_HOP_HINTS = re.compile(
    r"\b(and (also|then)|multi[- ]hop|both .+ and |trade-?offs?|why .+ and)\b", re.I
)
_EVIDENCE_HINTS = re.compile(
    r"\b(evidence|prove|proof|support|contradict|disagree|study|studies)\b", re.I
)
# Not preceded or followed by a digit or slash: "1/2000" and "0.2024" are not years.
_YEAR = re.compile(r"(?<![\d/.])(?:19|20)\d{2}(?![\d/.])")
_SECTION_WORDS = {
    "result": "results",
    "results": "results",
    "method": "methodology",
    "methodology": "methodology",
    "abstract": "abstract",
    "limitation": "limitations",
    "limitations": "limitations",
    "conclusion": "conclusion",
    "dataset": "dataset",
    "experiment": "experiments",
    "experiments": "experiments",
}
#: Tokens that look like named artifacts: acronyms, metric@k, versioned model names.
_SPECIFIC_TOKEN = re.compile(r"\b([A-Z]{2,}[A-Za-z0-9]*|\w+@\d+|\w+-?v?\d+(\.\d+)?)\b")


def classify_heuristically(query: str) -> QueryClassification:
    """Zero-cost classification used when no LLM is available.

    Deterministic, so ablation runs that hold classification constant are reproducible.
    """
    words = query.split()
    word_count = max(len(words), 1)

    specific_tokens = len(_SPECIFIC_TOKEN.findall(query))
    keyword_specificity = min(1.0, specific_tokens / max(word_count * 0.3, 1.0))
    if _BENCHMARK_HINTS.search(query):
        keyword_specificity = min(1.0, keyword_specificity + 0.35)

    semantic_complexity = min(1.0, 0.25 + word_count / 40)
    if _COMPARISON_HINTS.search(query) or _MULTI_HOP_HINTS.search(query):
        semantic_complexity = min(1.0, semantic_complexity + 0.25)
    if _DEFINITION_HINTS.search(query):
        semantic_complexity = max(0.1, semantic_complexity - 0.2)

    if _COMPARISON_HINTS.search(query):
        intent = QueryIntent.COMPARISON
    elif _BENCHMARK_HINTS.search(query):
        intent = QueryIntent.BENCHMARK
    elif _DEFINITION_HINTS.search(query):
        intent = QueryIntent.DEFINITION
    elif _EVIDENCE_HINTS.search(query):
        intent = QueryIntent.EVIDENCE
    elif _METHOD_HINTS.search(query):
        intent = QueryIntent.METHODOLOGY
    else:
        intent = QueryIntent.EXPLORATORY

    preferred_sections: list[str] = []
    lowered = query.lower()
    for word, section in _SECTION_WORDS.items():
        if re.search(rf"\b{word}\b", lowered) and section not in preferred_sections:
            preferred_sections.append(section)

    metadata_filters: dict[str, object] = {}
    years = [int(match.group()) for match in _YEAR.finditer(query)]
    if years:
        # "since 2024" / "after 2024" reads as a lower bound; a bare year as equality.
        if re.search(r"\b(since|after|from|newer than|>=?)\b", lowered):
            metadata_filters["publication_year"] = {"$gte": min(years)}
        elif re.search(r"\b(before|until|older than|<=?)\b", lowered):
            metadata_filters["publication_year"] = {"$lte": max(years)}
        elif len(years) == 1:
            metadata_filters["publication_year"] = years[0]

    return QueryClassification(
        intent=intent,
        keyword_specificity=round(keyword_specificity, 3),
        semantic_complexity=round(semantic_complexity, 3),
        requires_multi_hop=bool(_MULTI_HOP_HINTS.search(query)) or intent is QueryIntent.COMPARISON,
        preferred_sections=preferred_sections,
        metadata_filters=metadata_filters,
    )


ALLOWED_FILTER_KEYS = frozenset(
    {"publication_year", "datasets", "methods", "topics", "authors", "document_type"}
)


def sanitize_filters(filters: dict[str, object]) -> dict[str, object]:
    """Drop filter keys the vector store does not index.

    A hallucinated key would silently match nothing and quietly zero out recall, which is
    far worse than ignoring it.
    """
    return {key: value for key, value in filters.items() if key in ALLOWED_FILTER_KEYS}


class QueryClassifier:
    """LLM classification with a deterministic heuristic fallback."""

    def __init__(
        self, *, llm: StructuredLLM | None = None, breaker: CircuitBreaker | None = None
    ) -> None:
        self.llm = llm
        # Without this, a durably unavailable model costs a network round-trip on every
        # single query before falling back (§36).
        self.breaker = breaker or CircuitBreaker("query_classifier", failure_threshold=3)

    async def classify(self, query: str) -> QueryClassification:
        if self.llm is None or not self.breaker.allow():
            return classify_heuristically(query)

        try:
            classification = await self.llm.parse(
                QueryClassification,
                prompt=f"Classify this research query:\n\n{query}",
                system=SYSTEM_PROMPT,
                node="query_classification",
            )
        # Broad by design: classification must never block a search.
        except Exception as error:
            self.breaker.record_failure()
            logger.warning("query_classification_failed", error=repr(error))
            return classify_heuristically(query)

        self.breaker.record_success()

        dropped = set(classification.metadata_filters) - ALLOWED_FILTER_KEYS
        if dropped:
            logger.warning("query_classification_dropped_filters", keys=sorted(dropped))
        return classification.model_copy(
            update={"metadata_filters": sanitize_filters(classification.metadata_filters)}
        )
