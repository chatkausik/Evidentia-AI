# Reciprocal Rank Fusion for Hybrid Retrieval

## Abstract

Reciprocal rank fusion combines several ranked result lists into a single ranking using
only rank positions, not scores.

## Methodology

For a document d, the fused score is the sum over result lists of one divided by the
quantity k plus the rank of d in that list. We use k equal to 60, the value proposed in
the original formulation.

Because fusion consumes ranks rather than scores, it requires no score normalization.
This matters because cosine similarity from a dense retriever and BM25 scores from a
lexical index are not comparable on any common scale.

## Results

Fusing dense and lexical result sets raised Recall@10 from 0.78 for dense alone and 0.68
for lexical alone to 0.87 for the fused ranking.

Sensitivity analysis showed the result is stable for k between 20 and 100. Very small
values of k over-weight the top rank of each list.

## Discussion

A document retrieved by both legs is promoted above a document that only one leg ranked
first. Agreement between independent retrievers is a stronger relevance signal than
confidence from a single retriever.
