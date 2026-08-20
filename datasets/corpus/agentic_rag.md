# Agentic Retrieval-Augmented Generation for Multi-Hop Question Answering

## Abstract

We study whether agentic retrieval, in which a planner decomposes a question into
sub-questions and searches each independently, improves multi-hop question answering
relative to single-shot retrieval-augmented generation. Across three benchmarks the
agentic system improves answer accuracy while increasing end-to-end latency.

## Introduction

Conventional retrieval-augmented generation issues one query, retrieves a fixed number
of passages, and generates an answer. This works well when the answer lives in a single
passage. It degrades when a question requires combining facts that no single passage
contains.

## Methodology

Our planner emits between three and eight sub-questions per input question. Each
sub-question is retrieved independently using a hybrid retriever that combines dense
embeddings with BM25 lexical matching. The two result sets are merged with reciprocal
rank fusion using k equal to 60, then reranked with a cross-encoder.

An evidence sufficiency evaluator inspects the retrieved evidence after each round. When
coverage is judged insufficient, the planner rewrites its queries and retrieves again,
up to a maximum of four iterations.

## Experiments

### Dataset

We evaluate on HotpotQA, 2WikiMultiHopQA and MuSiQue. HotpotQA contributes 7,405
development questions requiring two supporting passages each.

### Metrics

We report Recall@10 for retrieval quality and exact-match answer accuracy for end-to-end
performance.

## Results

Agentic retrieval reached Recall@10 of 0.94 on HotpotQA, compared with 0.87 for
single-shot hybrid retrieval and 0.78 for dense retrieval alone.

| System | Recall@10 | Answer EM | Latency |
|---|---|---|---|
| Dense only | 0.78 | 0.61 | 1.2s |
| Hybrid | 0.87 | 0.68 | 1.5s |
| Hybrid + rerank | 0.91 | 0.71 | 2.0s |
| Agentic hybrid | 0.94 | 0.76 | 5.4s |

Table 1: Retrieval and answer quality on HotpotQA.

The corrective retrieval loop recovered gold evidence in 41 percent of the cases where
the first retrieval round missed it entirely.

## Limitations

Agentic retrieval increased median latency from 1.5 seconds to 5.4 seconds, a 3.6x
regression. On single-hop questions the agentic system offered no measurable accuracy
benefit while still paying the full latency cost.

## Conclusion

Agentic retrieval helps when questions genuinely require multiple hops. Practitioners
should route single-hop questions to the cheaper single-shot pipeline.
