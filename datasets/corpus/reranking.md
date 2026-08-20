# Cross-Encoder Reranking in Retrieval Pipelines

## Abstract

Reranking applies a cross-encoder to a shortlist produced by a cheaper first-stage
retriever. We quantify the precision gain and the latency cost.

## Methodology

The first stage retrieves 30 candidates. A cross-encoder scores each query-passage pair
jointly and returns the top 8. Unlike a bi-encoder, the cross-encoder sees the query and
the passage together, which is what allows it to judge relevance directly.

## Results

Reranking lifted NDCG@10 from 0.80 to 0.91 on our internal benchmark, a relative
improvement of 13.75 percent. Recall@10 was unchanged, as expected: reranking reorders a
candidate set but cannot introduce documents the first stage never retrieved.

Median added latency was 480 milliseconds for a 30-candidate shortlist.

## Discussion

Because reranking cannot recover missing evidence, first-stage recall is the binding
constraint on the whole pipeline. Teams that tune reranking before fixing recall are
optimizing the wrong stage.

## Limitations

Cross-encoder latency grows linearly with shortlist size, making very large shortlists
impractical for interactive use.
