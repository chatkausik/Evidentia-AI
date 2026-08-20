# Evidentia AI

**Autonomous Research & Evidence Intelligence Platform**

Evidentia investigates a research question across a document corpus, retrieves supporting
*and contradicting* evidence, verifies every citation, and produces a report in which no
claim ships without a source that entails it.

It is not "retrieve then generate". The loop is:

```text
Question → plan → sub-questions → hybrid retrieval (per sub-question, in parallel)
         → rerank → extract claims → find supporting + contradicting evidence
         → assess sufficiency ──insufficient──▶ rewrite queries, retrieve again
                   │ sufficient
                   ▼
           synthesize → verify claims → verify citations → report
```

The full specification is
[`System Design — Autonomous Research & Evidence Intelligence Agent.md`](System%20Design%20—%20Autonomous%20Research%20%26%20Evidence%20Intelligence%20Agent.md).
Working conventions and invariants live in [`CLAUDE.md`](CLAUDE.md).

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 | Scaffold, config, logging, retry policy | ✅ |
| M1 | Ingestion → hybrid retrieval → retrieval evaluation | ✅ |
| — | Real benchmark corpus (BEIR SciFact) + measured gate | ✅ |
| M2 | LangGraph agents, corrective retrieval loop | — |
| M3 | Evidence intelligence, claim + citation verification | — |
| M4 | Evaluation platform, LLM judge, ablation ladder | — |
| M5 | FastAPI: documents, search, evals | partial — research endpoints are 501 until M2/M3 |
| M6 | Research Studio (Next.js) | partial — retrieval, corpus and evaluation views |

`ruff` and `mypy` clean.

### Measured retrieval quality

BEIR **SciFact** — 300 human-judged scientific claims over 5,183 paper abstracts,
`text-embedding-3-large`, no reranker:

| Pipeline | Recall@10 | NDCG@10 | MRR | p50 latency |
|---|---:|---:|---:|---:|
| Dense only | 0.8916 | 0.7656 | 0.7347 | 306 ms |
| BM25 only (SQLite FTS5) | 0.7858 | 0.6699 | 0.6405 | 71 ms |
| Hybrid + RRF | 0.8797 | 0.7403 | 0.7054 | 344 ms |

**M1 gate (Recall@10 > 0.85): PASS.**

Published BEIR BM25 on SciFact is nDCG@10 ≈ 0.665; our lexical leg measures 0.6699, which
independently validates it against an external reference.

RRF fusion does not beat dense-only here on NDCG@10 at any fusion weight tested, while
Recall@10 is a statistical tie. That is *not* yet a verdict on hybrid retrieval: the
measurement has no reranker in it, and fusion's job is to feed the reranker a better
candidate pool. See "Open questions" in [`CLAUDE.md`](CLAUDE.md).

## Quickstart

```bash
uv sync
cp .env.example .env        # optional: works fully offline without any keys

# Fully offline run — no API keys required
export EMBEDDING_BACKEND=hashing RERANK_BACKEND=none EVIDENTIA_VECTOR_BACKEND=local

uv run evidentia ingest datasets/corpus --namespace research
uv run evidentia search "Why is first-stage recall the binding constraint?" -n research --debug
uv run evidentia eval retrieval -n research
```

### Reproducing the benchmark numbers

```bash
export EMBEDDING_BACKEND=openai RERANK_BACKEND=none   # needs OPENAI_API_KEY

uv run evidentia dataset import scifact -n scifact --estimate-only   # ~$0.22, 1.7M tokens
uv run evidentia dataset import scifact -n scifact                   # ~90s
uv run evidentia eval retrieval -d datasets/gold/scifact-test.json -n scifact
```

See [`datasets/gold/README.md`](datasets/gold/README.md) for why SciFact is the gold set
and why the hand-written `seed.json` numbers should never be reported.

`--debug` prints the §11 audit trail for every hit: which retriever leg found it, at what
rank, its RRF score and its rerank score.

## Running the server and UI

Two shells:

```bash
make api    # FastAPI on http://127.0.0.1:8100  (docs at /docs)
make web    # Research Studio on http://localhost:3100
```

The Studio has four views:

| View | State |
|---|---|
| **Retrieval debugger** — hybrid search with the full §11 rank trace, per-stage toggles | live |
| **Corpus** — ingested documents with their chunking/embedding versions | live |
| **Evaluation** — every recorded run with the Recall@10 gate | live |
| **Research** — the agentic loop | inert until M2/M3 |

The research console deliberately shows the pipeline and the SSE event vocabulary rather
than a mock. A fabricated report with invented citations would be indistinguishable from a
real one, which is the exact failure this system exists to prevent — so `/v1/research`
returns 501 rather than synthetic data.

A status bar across every page shows which backends are actually wired up, because a run on
the offline embedder or with reranking disabled produces numbers that look normal and mean
something different.

## Architecture (implemented so far)

```text
  documents ──► parse ──► chunk ──► extract metadata ──► embed ──► vector store
                  │         │                                          │
             typed blocks   └── parent 800-1600 tok                     │
             (never split       retrieval 300-600 tok ─────────────┐    │
              tables, equations, sentence spans                    │    │
              lists, captions,                                     ▼    ▼
              references)                                     SQLite   Pinecone
                                                              FTS5     / local
                                                                │        │
  query ──► classify ──► ┌─────────────────────────────────────┘        │
                         │  lexical (BM25)        dense (cosine) ◄───────┘
                         └──────────┬──────────────────┘
                                    ▼
                       Reciprocal Rank Fusion (k=60)
                                    ▼
                        cross-encoder rerank (top 8)
```

Three backends are explicit switches, each failing loudly rather than degrading silently:
`EMBEDDING_BACKEND` (OpenAI / offline hashing), `RERANK_BACKEND` (Cohere / none),
`EVIDENTIA_VECTOR_BACKEND` (Pinecone / local). Claude (`claude-opus-5`) does all agent work.

## Evaluation

`datasets/gold/seed.json` is a **14-question harness seed**, not a release dataset. §20 calls
for 100 questions in development and 300–500 for a portfolio release; the `Recall@10 > 0.85`
gate is only meaningful against a corpus of realistic size.

```bash
uv run evidentia eval retrieval -n research   # exits 1 if the gate fails
```

## Development

```bash
make test        # pytest
make check       # lint + types + tests
make help        # all targets
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
