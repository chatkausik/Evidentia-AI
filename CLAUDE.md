# Evidentia AI — CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

**Evidentia AI** (internal codename **AREIA** — Autonomous Research & Evidence Intelligence Agent) is an
agentic RAG platform. It does not answer questions from retrieved text; it **builds an evidence-backed
argument** and refuses to ship a claim that no source entails.

```text
Question → Understand intent → Research plan → Sub-questions
    → Hybrid retrieval (per sub-question, in parallel)
    → Rerank → Extract claims
    → Find supporting evidence → Find contradicting evidence
    → Assess sufficiency ──insufficient──▶ rewrite queries, retrieve again
              │ sufficient
              ▼
    Synthesize → Verify claims → Verify citations → Final report
```

## Source of truth

`System Design — Autonomous Research & Evidence Intelligence Agent.md` (2,765 lines) is the specification.
This file summarizes it and **never contradicts it**. Cite it by section when working: `§6 Chunking`,
`§9 Hybrid Retrieval`, `§13 LangGraph State`, `§17 Sufficiency`, `§18 Verification`, `§37 Budget Guardrails`.
When design and code disagree, the design doc wins unless this file records a deliberate deviation (below).

The current implementation plan lives at `~/.claude/plans/robust-splashing-nygaard.md`.

## Stack

| Layer | Choice |
|---|---|
| Language | Python 3.12, `uv` |
| Agents / LLM | Claude **`claude-opus-5`** via the `anthropic` SDK |
| Orchestration | LangGraph (`SqliteSaver` checkpointer) |
| Validation | Pydantic v2 at every component boundary |
| API | FastAPI + SSE |
| Dense vectors | Pinecone (behind a `VectorStore` protocol; local in-memory adapter for tests) |
| Embeddings | OpenAI `text-embedding-3-large` |
| Lexical | SQLite FTS5 `bm25()` |
| Fusion | Reciprocal Rank Fusion, `k=60` |
| Reranking | Cohere `rerank-v3.5` |
| Metadata / evidence graph | SQLite |
| Blob storage | local `./data` directory |
| Frontend | Next.js 15 + TypeScript + Tailwind + shadcn/ui + TanStack Query |

### Deliberate deviation from the design doc

§9 specifies Pinecone sparse/BM25 for the lexical leg. Because OpenAI supplies the dense embeddings, the
lexical leg uses **SQLite FTS5 BM25** instead: free, deterministic, IDF computed over the real corpus, works
identically in Pinecone and local-fallback modes, and chunk text has to live in SQLite anyway for
parent-chunk expansion and sentence-span evidence. The two-stage separate-retriever + RRF architecture is
otherwise preserved exactly.

## The provider boundary — most important convention

Three vendors, three non-overlapping jobs. **Mixing them in one module is a review-blocking error.**

- **`anthropic`** — every LLM/agent call. Model `claude-opus-5`. Use `thinking={"type": "adaptive"}` and
  structured output via `client.messages.parse()` with the Pydantic model as the schema.
  Never pass `budget_tokens` and never use an assistant prefill — both return 400 on Opus 5.
- **`openai`** — embeddings only, only in `ingestion/embeddings.py` and `retrieval/dense.py`. Never chat.
- **`cohere`** — reranking only, only in `retrieval/reranker.py`.

## Layout

```text
src/evidentia/
  config/        settings.py — keys, the three backend switches, model/chunking versions
  models/        document.py retrieval.py evaluation.py — the Pydantic contracts (§7 §8 §10 §11 §20)
  observability/ logging.py (structlog + run/trace binding) retry.py (the shared @resilient policy)
  llm.py         the ONLY module importing `anthropic`; ClaudeClient + ScriptedLLM test double
  ingestion/     tokens.py parser.py chunker.py metadata.py embeddings.py pipeline.py
  storage/       schema.py database.py (repos + FTS5 BM25) blobs.py vectorstore.py (protocol + adapters)
  retrieval/     dense.py sparse.py fusion.py reranker.py classifier.py hybrid.py
  evals/         metrics.py dataset.py retrieval.py
  runtime.py     composition root — CLI, API and graph all wire components through this
  cli.py         typer entrypoint
  api/           app.py deps.py schemas.py routers/ — FastAPI (§25)
  agents/ graph/ evidence/         — M2/M3, not yet populated
apps/web/        Next.js Research Studio — app/ (routes) components/ lib/api.ts
datasets/corpus/ seed documents;  datasets/gold/ seed gold questions
tests/{unit,integration,e2e}/
```

**Status: M0 + M1 complete** (scaffold, ingestion, hybrid retrieval, retrieval evaluation),
evaluated against a real benchmark. `ruff` and `mypy` clean. M2 (LangGraph agents) is next.

**Measured on BEIR SciFact** (300 human-judged claims, 5,183 abstracts,
`text-embedding-3-large`, no reranker):

| Pipeline | Recall@10 | NDCG@10 | MRR | p50 |
|---|---:|---:|---:|---:|
| Dense only | 0.8916 | 0.7656 | 0.7347 | 306 ms |
| BM25 only | 0.7858 | 0.6699 | 0.6405 | 71 ms |
| Hybrid + RRF | 0.8797 | 0.7403 | 0.7054 | 344 ms |

Published BEIR BM25 on SciFact is nDCG@10 ≈ 0.665; ours is 0.6699, which independently
validates the lexical leg. **RRF currently loses to dense alone on this corpus** — see
"Open questions" below.

## Commands

```bash
uv sync                                   # install
make test                                 # pytest (no live provider calls)
make check                                # lint + types + tests

make api                                  # FastAPI on :8100 (OpenAPI at /docs)
make web                                  # Research Studio on :3100

evidentia config                          # resolved settings, secrets masked
evidentia ingest datasets/corpus -n research
evidentia search "<query>" -n research --debug   # hybrid search + full rank trace
evidentia eval retrieval -n research      # Recall@K / NDCG / MRR; exits 1 if the gate fails

# Fully offline (no API keys of any kind):
EMBEDDING_BACKEND=hashing RERANK_BACKEND=none evidentia ingest datasets/corpus -n research
```

Not yet implemented: `evidentia research` (M2), `evidentia eval ablation` (M4), and the
`/v1/research` endpoints (M2/M3 — they return 501, never synthetic data).

The frontend uses Next.js + Tailwind + TanStack Query, but **not** shadcn/ui: its CLI
copies a large component tree in, and these four views need a handful of small components.
Revisit if the UI grows.

## Conventions

- Pydantic v2 models cross every module boundary. A bare `dict` crossing one is a bug.
- `async` throughout — retrieval fan-out and sub-question research run concurrently.
- Every external call is wrapped in the shared `tenacity` retry: `stop_after_attempt(4)`,
  `wait_exponential(multiplier=1, min=1, max=15)`, plus jitter and a timeout (§36).
- `structlog`, JSON output, with `run_id` and `trace_id` bound in context (§41). Every agent node writes an
  `agent_events` row: node, model, tokens, latency, retrieved chunk ids, rerank scores, cost.
- Retrieval results always carry the full audit trail — `dense_rank`, `sparse_rank`, `rrf_score`,
  `rerank_score`, `final_rank` (§11). This is what makes ablations and the retrieval debugger possible.

## Invariants — do not break these

1. **Chunking (§6).** Never split across tables, equations, bullet groups, subsection boundaries, captions,
   or references. The guard function has its own unit tests; keep them green.
2. **Idempotent ingestion (§34).** Skip when `SHA256(bytes)` + `chunking_version` + `embedding_model_version`
   all match an existing document. `--force` is the only override.
3. **Embedding versioning (§35).** Never silently overwrite an embedding model. Bump `embedding_version`,
   re-embed in the background, gate on evaluation, then switch.
4. **Budget guardrails (§37).** Every research run carries a `ResearchBudget`
   (`max_iterations`, `max_subquestions`, `max_searches`, `max_documents`, `max_llm_calls`, `token_budget`).
   LangGraph terminates hard on exhaustion. An agentic loop without a budget is an outage.
5. **Citation integrity (§18).** No claim reaches a report unless its citation passes
   `valid_source AND chunk_exists AND entails_claim`. Failures are removed, weakened, or re-retrieved —
   never waved through.
6. **Retrieval gates the agents (§52).** Do not tune agent behaviour to compensate for weak retrieval.
   Recall@10 > 0.85 on the gold set first; the reranker cannot recover evidence that was never retrieved.
7. **Document ids are content-derived** — `doc_{sha256[:12]}`, so chunk ids are stable across
   re-ingestion and gold datasets can reference them. Never reintroduce random ids.
8. **Backends are explicit, never silent fallbacks.** `EMBEDDING_BACKEND`, `RERANK_BACKEND` and
   `EVIDENTIA_VECTOR_BACKEND` each fail loudly on a missing key rather than quietly degrading —
   a silently weaker pipeline produces metrics that look fine and mean nothing.
9. **Eval granularity follows the label.** `gold_chunks`/`gold_snippets` score at chunk
   granularity; `gold_documents` collapses retrieved chunks to documents first. Mixing them
   divides by the wrong denominator.
10. **Document ids are scoped to their namespace** — `doc_{sha256(namespace + content)[:12]}`.
    Namespaces are the tenancy boundary (§8, §39); a purely content-derived id collides on
    the `documents` primary key across namespaces and the upsert silently overwrites the
    other tenant's row.
11. **Inferred filters may never zero out retrieval.** A filter the *classifier* guessed is
    retried away when it eliminates every dense candidate; a filter the *caller* passed is
    honoured exactly. The two provenances are not interchangeable.
12. **Evaluation runs deterministic classification.** `evidentia eval` defaults to
    `--no-llm-classifier`: a model call per query is slow, costs money per run, and can vary
    or refuse between runs, which breaks the §24 requirement that an ablation isolate one
    variable.

## Open questions

**Does RRF fusion earn its keep?** Unresolved — do not change the defaults on this evidence.

A weight sweep on SciFact (300 questions, `lexical_weight` 0.2–0.6):

| lexical_weight | Recall@10 | NDCG@10 |
|---:|---:|---:|
| 0.20 (clamp floor) | 0.8961 | 0.7511 |
| 0.50 | 0.8922 | 0.7516 |
| 0.60 | 0.8599 | 0.7339 |
| *dense only* | *0.8916* | *0.7656* |

Reading it honestly:

- **Recall@10 is a tie.** Best fusion 0.8961 vs dense 0.8916 — 0.45pp is ~1.4 questions out
  of 300. Noise. Do not report it as a win.
- **NDCG@10 is consistently lower for fusion** at every weight tested. Consistency across
  five configs makes this a real effect, not noise.
- **Only 0.6 clearly degrades**, so the curve is flat across most of the usable range.
- The `[0.2, 0.8]` clamp on `lexical_weight` is binding at the low end. The optimum may sit
  below 0.2 — but since NDCG does not improve as it falls, lowering the clamp is not
  obviously the fix.

Two reasons this is not yet a verdict on fusion:

1. **There is no reranker in the measurement** (no `COHERE_API_KEY`). §11's argument is that
   first-stage retrieval maximizes *recall* and the reranker converts it to precision.
   Fusion's job is to hand the reranker a better candidate pool, so R@10 is the metric that
   matters for it — and NDCG@10 of an *unreranked* list understates it. Re-measure with
   reranking before concluding.
2. **One corpus, one domain.** SciFact is biomedical claim verification, where BM25 is
   unusually weak relative to dense (0.670 vs 0.766). The case for a lexical leg (§9) is
   exact technical terms, which this benchmark may not exercise. Add NFCorpus or ArguAna
   before generalizing.

## Out of scope right now

Deferred deliberately — do not add these without being asked:

- Auth, multi-tenancy enforcement, rate limiting (design Phase 5, §40)
- Postgres, Redis, S3/MinIO, Celery workers (Phase 5) — SQLite + `./data` + FastAPI `BackgroundTask` stand in
- Docker, Kubernetes, Terraform, SQS/Kafka, autoscaling (Phase 7, §44)
- CI/CD and the AI quality gate (§45)
- Prometheus / Grafana / OpenTelemetry (§41) — structlog + the `agent_events` table cover observability

`namespace` is threaded through every model, store call and API request so Phase 5 multi-tenancy is additive
rather than a refactor. Keep it that way.

## Environment

See `.env.example` for the full surface. The three backend switches decide which keys are
required:

| Switch | Values | Requires |
|---|---|---|
| `EMBEDDING_BACKEND` | `openai` \| `hashing` | `OPENAI_API_KEY` for `openai` |
| `RERANK_BACKEND` | `cohere` \| `none` | `COHERE_API_KEY` for `cohere` |
| `EVIDENTIA_VECTOR_BACKEND` | `pinecone` \| `local` | `PINECONE_API_KEY` for `pinecone` |

`ANTHROPIC_API_KEY` is optional: without it, metadata extraction and query classification
fall back to deterministic heuristics and log a warning, rather than failing ingestion.

`hashing` is a real lexical embedder (hashed bag-of-words), not a stub — good enough to make
the local backend usable offline, but with no semantic generalization. **Never publish a
retrieval metric measured under it.**

Tests run with all three switches in offline mode and no API keys — provider calls are stubbed,
and `tests/conftest.py` strips credentials so an accidental live call fails loudly.
