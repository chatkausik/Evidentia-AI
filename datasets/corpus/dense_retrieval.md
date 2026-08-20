# Dense Passage Retrieval: A Baseline Study

## Abstract

Dense passage retrieval encodes questions and passages into a shared vector space using
a dual encoder. We characterize where dense retrieval succeeds and where lexical methods
remain preferable.

## Methodology

We train a dual encoder with in-batch negatives and evaluate nearest-neighbour search
over the resulting embedding index. No lexical signal is used at query time.

## Results

Dense retrieval reached Recall@10 of 0.78 on HotpotQA. Performance degraded sharply on
questions containing rare technical terminology, exact metric names, or version strings,
where the embedding space collapses distinctions that a lexical index preserves.

On a held-out slice of questions containing at least one out-of-vocabulary technical
token, dense Recall@10 fell to 0.52 while BM25 reached 0.71.

## Discussion

Dense and lexical retrieval fail in complementary ways. Dense retrieval misses exact
terms; lexical retrieval misses paraphrases and synonyms. This complementarity is the
central argument for hybrid retrieval.

## Limitations

Our dual encoder was trained on general-domain data. Domain-adapted encoders may narrow
the gap on technical terminology.
