# Evaluating Retrieval-Augmented Systems

## Abstract

We argue that retrieval-augmented systems require layered evaluation: retrieval quality,
reranking lift, generation faithfulness, and agent behaviour must be measured separately.

## Methodology

We construct a gold dataset in which each question is labelled with the documents and
passages that contain its answer. Retrieval is scored with Recall@K, Precision@K, MRR and
NDCG. Generation is scored by an LLM judge on accuracy, completeness, faithfulness and
citation quality.

## Results

Answer accuracy alone proved a poor diagnostic. In 34 percent of failing cases the
generator was faithful to the evidence it received and the true fault was retrieval.

Reporting retrieval and generation separately localized the fault in every case we
examined.

## Discussion

A single end-to-end accuracy number tells you that something is broken but not what.
Layered metrics tell you which stage to fix.

## Limitations

LLM judges exhibit position bias and self-preference. We mitigate but do not eliminate
this through randomized presentation order.
