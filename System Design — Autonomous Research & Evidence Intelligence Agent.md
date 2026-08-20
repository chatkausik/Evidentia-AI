# Autonomous Research & Evidence Intelligence Agent

**Version:** 1.0  
**Project type:** Production-grade Agentic RAG / Evidence Intelligence Platform  
**Primary stack:** Python, FastAPI, Pydantic v2, PydanticAI, LangGraph, Pinecone, PostgreSQL, Redis, object storage, Docker/Kubernetes

---

## 1. Executive Summary

The **Autonomous Research & Evidence Intelligence Agent (AREIA)** is a scalable multi-agent research system that investigates complex questions across large document collections, retrieves supporting and conflicting evidence, verifies claims, identifies gaps, and produces citation-grounded research reports.

Unlike traditional RAG:

```text
Question → Retrieve → Generate
```

AREIA uses an iterative research workflow:

```text
Question
   ↓
Understand Intent
   ↓
Build Research Plan
   ↓
Generate Sub-Questions
   ↓
Hybrid Retrieval
   ↓
Rerank Evidence
   ↓
Extract Claims
   ↓
Find Supporting Evidence
   ↓
Find Contradicting Evidence
   ↓
Assess Evidence Sufficiency
       ↓
   insufficient?
     ↙       ↘
   yes       no
    ↓         ↓
Retrieve     Synthesize
Again            ↓
             Verify Claims
                  ↓
             Verify Citations
                  ↓
             Final Report
```

The architecture is intentionally built around **LangGraph's stateful orchestration model**, because LangGraph supports durable execution, persistence, human-in-the-loop workflows, and deterministic + agentic steps in the same graph.

The system targets:

- Research papers
- Technical documentation
- Internal knowledge bases
- Benchmark reports
- Industry reports
- PDFs
- Experiment results
- Web research
- Engineering documentation

The key differentiator is that the system does not merely retrieve relevant text.

It builds an **evidence-backed argument**.

---

# 2. Core Use Case

Example user question:

> Does Agentic RAG significantly outperform traditional RAG for multi-hop enterprise question answering, and what are the major tradeoffs?

AREIA should automatically break this into research tasks such as:

```text
Q1. What defines Agentic RAG?
Q2. What defines conventional RAG?
Q3. Which benchmarks compare them?
Q4. How do they differ on multi-hop QA?
Q5. What improvements have been measured?
Q6. What latency/cost penalties occur?
Q7. Which studies disagree?
Q8. Under what conditions does Agentic RAG fail?
```

Evidence is then independently retrieved for each question.

Final output:

```text
Research conclusion
├── Key findings
├── Supporting evidence
├── Contradicting evidence
├── Benchmark comparison
├── Limitations
├── Confidence
└── Source citations
```

---

# 3. Goals

The production system should support:

- millions of document chunks;
- multi-tenant knowledge bases;
- semantic + lexical retrieval;
- metadata-aware retrieval;
- iterative agentic search;
- structured Pydantic responses;
- evidence provenance;
- citation validation;
- research memory;
- parallel agent execution;
- asynchronous ingestion;
- automatic retrieval evaluation;
- LLM-as-judge evaluation;
- experiment tracking;
- horizontal scaling;
- fault-tolerant research runs;
- streaming results to the UI.

### Non-goals

The initial system will not attempt to:

- train foundation models;
- replace domain experts;
- automatically treat every retrieved source as trustworthy;
- generate conclusions without traceable evidence.

---

# 4. High-Level Architecture

```text
                         ┌──────────────────────────┐
                         │        React / Next.js   │
                         │       Research Studio    │
                         └─────────────┬────────────┘
                                       │
                              REST / SSE / WebSocket
                                       │
                         ┌─────────────▼────────────┐
                         │         FastAPI          │
                         │      API Gateway         │
                         └─────────────┬────────────┘
                                       │
                         ┌─────────────▼────────────┐
                         │      Research Service    │
                         │        LangGraph         │
                         └─────────────┬────────────┘
                                       │
          ┌────────────────────────────┼────────────────────────┐
          │                            │                        │
          ▼                            ▼                        ▼
 Research Planner              Retrieval Service        Evidence Engine
          │                            │                        │
          │                   ┌────────┴────────┐               │
          │                   │                 │               │
          │              Dense Search        Sparse/BM25        │
          │                   │                 │               │
          │                   └────────┬────────┘               │
          │                            │                        │
          │                           RRF                       │
          │                            │                        │
          │                         Reranker                    │
          │                            │                        │
          └────────────────────────────┼────────────────────────┘
                                       │
                            ┌──────────▼──────────┐
                            │      Pinecone       │
                            │    Vector Store     │
                            └─────────────────────┘

            ┌───────────────────┐        ┌──────────────────┐
            │ PostgreSQL        │        │ Redis            │
            │ metadata/state    │        │ cache/queues     │
            └───────────────────┘        └──────────────────┘

            ┌───────────────────────────────────────────────┐
            │ S3 / MinIO                                    │
            │ PDFs, parsed documents, raw source artifacts │
            └───────────────────────────────────────────────┘
```

---

# 5. Twelve Production Components

## Component 1 — Document Intake Service

Responsible for accepting documents from:

- PDF uploads
- HTML
- Markdown
- text files
- APIs
- research datasets
- cloud object storage

Endpoint:

```http
POST /v1/documents
```

Processing starts asynchronously.

Example response:

```json
{
  "document_id": "doc_18273",
  "status": "queued"
}
```

Raw content is immediately stored in S3-compatible object storage.

---

# 6. Component 2 — Intelligent Parsing & Chunking Engine

Generic fixed-size chunking is insufficient for research documents.

AREIA uses **document-aware hierarchical chunking**.

### Paper hierarchy

```text
Paper
│
├── Abstract
│
├── Introduction
│
├── Related Work
│
├── Methodology
│
├── Experiments
│     ├── Dataset
│     ├── Configuration
│     └── Metrics
│
├── Results
│
├── Discussion
│
└── Limitations
```

### Chunk types

Three levels are created.

```text
Document
   ↓
Parent chunks
800–1600 tokens
   ↓
Retrieval chunks
300–600 tokens
   ↓
Sentence-level evidence spans
```

The smaller chunks improve retrieval precision.

Parent chunks provide sufficient context after retrieval.

### Chunking strategy

```python
if document_type == "research_paper":
    section_aware_chunking()

elif document_type == "technical_document":
    heading_aware_chunking()

elif document_type == "report":
    semantic_chunking()

else:
    recursive_semantic_chunking()
```

### Important rule

Never split blindly across:

- tables;
- equations;
- bullet groups;
- subsection boundaries;
- captions;
- references.

---

# 7. Component 3 — Metadata & Knowledge Extraction

During ingestion an extraction agent creates structured metadata.

```python
from datetime import date
from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    document_id: str

    title: str
    authors: list[str] = []

    publication_year: int | None = None
    publication_date: date | None = None

    venue: str | None = None
    doi: str | None = None

    topics: list[str] = []
    methods: list[str] = []
    datasets: list[str] = []
    models: list[str] = []

    document_type: str

    extraction_confidence: float = Field(
        ge=0,
        le=1
    )
```

This metadata provides powerful filters later.

For example:

```text
publication_year >= 2024
section = results
dataset = HotpotQA
method = agentic_rag
```

---

# 8. Component 4 — Pinecone Knowledge Layer

I recommend one logical Pinecone environment with separate namespaces for tenancy or corpus boundaries.

Example:

```text
Index: research-evidence

Namespaces:

tenant_acme
tenant_open_research
tenant_demo
```

Namespaces should primarily represent **tenant/security isolation**, rather than arbitrary document categories.

Document categories should be metadata.

---

## Vector Record

```python
class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    parent_chunk_id: str | None

    title: str
    section: str
    subsection: str | None

    chunk_type: str

    publication_year: int | None

    authors: list[str]
    topics: list[str]

    datasets: list[str]
    methods: list[str]

    text: str

    token_count: int

    source_uri: str | None

    page_number: int | None

    chunk_index: int
```

Pinecone metadata:

```json
{
  "document_id": "paper_001",
  "section": "results",
  "publication_year": 2026,
  "datasets": ["HotpotQA"],
  "methods": ["Agentic RAG"],
  "page_number": 9,
  "parent_chunk_id": "parent_113"
}
```

---

# 9. Component 5 — Hybrid Retrieval Engine

The retriever combines:

```text
Dense semantic retrieval
+
Lexical / sparse retrieval
+
Metadata filtering
+
Reranking
```

This matters because semantic retrieval may miss exact technical terms while lexical retrieval may miss paraphrases and synonyms. Pinecone's current hybrid-search documentation explicitly identifies these complementary weaknesses.

Pinecone currently supports both a combined dense+sparse index pattern and separate dense/sparse index patterns; a single combined index provides lower operational complexity, while separate indexes provide more control over independent retrieval and reranking.

For this project, I recommend **two-stage hybrid retrieval** for maximum experimentation and observability.

```text
                Query
                  │
          ┌───────┴────────┐
          ▼                ▼
     Dense Search       Lexical Search
        Top 30             Top 30
          │                │
          └───────┬────────┘
                  ▼
          Deduplicate by ID
                  │
                  ▼
      Reciprocal Rank Fusion
                  │
               Top 30
                  │
                  ▼
           Cross Encoder
              Reranker
                  │
                Top 8
```

---

## Reciprocal Rank Fusion

For document `d`:

```text
RRF(d) =
Σ 1 / (k + rank_i(d))
```

Typical starting point:

```text
k = 60
```

Example:

```python
def rrf(result_sets, k=60):

    scores = {}

    for results in result_sets:
        for rank, result in enumerate(results, start=1):

            scores.setdefault(result.id, 0)

            scores[result.id] += 1 / (k + rank)

    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
```

---

# 10. Query Classification

Before retrieval, classify the query.

```python
class QueryIntent(BaseModel):

    intent: Literal[
        "definition",
        "comparison",
        "benchmark",
        "methodology",
        "evidence",
        "multi_hop",
        "exploratory"
    ]

    keyword_specificity: float

    semantic_complexity: float

    requires_multi_hop: bool

    preferred_sections: list[str]

    metadata_filters: dict[str, str | int | list[str]]
```

This can influence retrieval strategy.

Example:

```text
"Results for Agentic RAG on HotpotQA 2025"

keyword_specificity = HIGH

→ increase lexical retrieval weight
```

versus:

```text
"What approaches improve retrieval reasoning?"

semantic complexity = HIGH

→ increase dense retrieval emphasis
```

Pinecone recommends evaluating hybrid weights against workload-specific relevance labels because there is no universally optimal semantic/lexical balance.

---

# 11. Component 6 — Reranking Service

Initial retrieval maximizes recall.

Reranking maximizes precision.

Pipeline:

```text
60 retrieval candidates
        ↓
RRF
        ↓
30 candidates
        ↓
Cross Encoder / Reranking Model
        ↓
8–12 evidence candidates
```

Input:

```text
QUERY:
Does multi-agent retrieval improve multi-hop QA?

DOCUMENT:
<chunk>
```

Output:

```text
relevance = 0.94
```

Store:

```python
class RankedEvidence(BaseModel):

    chunk_id: str

    dense_rank: int | None
    sparse_rank: int | None

    rrf_score: float

    rerank_score: float

    final_rank: int
```

This makes retrieval experiments completely auditable.

---

# 12. Component 7 — LangGraph Research Orchestrator

LangGraph is the central control plane.

This is where AREIA becomes **Agentic RAG rather than an advanced search engine**.

LangGraph is appropriate because its current architecture explicitly supports stateful, long-running workflows, durable execution, persistence, streaming and human oversight.

---

## Graph

```text
START
  │
  ▼
Analyze Question
  │
  ▼
Research Planner
  │
  ▼
Generate Sub Questions
  │
  ▼
┌───────────────────────────────────┐
│       Parallel Research Loop      │
│                                   │
│ Evidence Search                   │
│ Counter-Evidence Search           │
│ Benchmark Search                  │
│ Methodology Search                │
└─────────────────┬─────────────────┘
                  │
                  ▼
           Evidence Extraction
                  │
                  ▼
              Reranking
                  │
                  ▼
            Build Claims
                  │
                  ▼
        Evidence Sufficiency
             Evaluator
             /       \
           NO         YES
           │           │
           ▼           ▼
     Query Rewrite   Synthesis
           │           │
           └────┐      ▼
                │   Claim Verifier
                │      │
                │      ▼
                │ Citation Verifier
                │      │
                │      ▼
                └── Final Critic
                       │
                  /────┴────\
                FAIL         PASS
                 │             │
           targeted search     ▼
                 │         Final Report
                 └─────────────┘
```

---

# 13. LangGraph State

Pydantic should define the contracts exposed between components.

```python
class ResearchState(BaseModel):

    run_id: str

    question: str

    research_plan: "ResearchPlan | None" = None

    sub_questions: list["SubQuestion"] = []

    retrieved_evidence: list["Evidence"] = []

    claims: list["ResearchClaim"] = []

    missing_evidence: list[str] = []

    iterations: int = 0

    max_iterations: int = 4

    confidence: float = 0.0

    final_report: "ResearchReport | None" = None

    status: Literal[
        "planning",
        "retrieving",
        "evaluating",
        "synthesizing",
        "verifying",
        "completed",
        "failed"
    ] = "planning"
```

---

# 14. Research Planner

Planner output:

```python
class SubQuestion(BaseModel):

    id: str

    question: str

    purpose: str

    priority: Literal[
        "critical",
        "high",
        "medium",
        "low"
    ]

    evidence_types: list[str]

    completed: bool = False


class ResearchPlan(BaseModel):

    main_question: str

    interpretation: str

    hypotheses: list[str]

    sub_questions: list[SubQuestion]

    expected_evidence: list[str]

    search_strategy: str
```

Example:

```json
{
  "main_question": "Does Agentic RAG outperform traditional RAG?",
  "hypotheses": [
    "Agentic RAG improves multi-hop reasoning",
    "Agentic RAG increases latency",
    "Performance benefits depend on task complexity"
  ]
}
```

---

# 15. Component 8 — Evidence Intelligence Engine

Retrieved chunks are converted into explicit evidence objects.

```python
class Citation(BaseModel):

    document_id: str
    chunk_id: str

    page: int | None

    section: str

    source_uri: str | None


class Evidence(BaseModel):

    evidence_id: str

    claim: str

    supporting_text: str

    evidence_type: Literal[
        "supporting",
        "contradicting",
        "neutral"
    ]

    relevance: float
    source_quality: float
    confidence: float

    citation: Citation
```

This is fundamentally different from passing random chunks to an LLM.

The system knows:

```text
Claim A
   ↓
Evidence E31
Evidence E92
Evidence E114

Claim B
   ↓
Evidence E43

Counterclaim B
   ↓
Evidence E71
```

---

# 16. Research Evidence Graph

PostgreSQL initially stores relationships.

```text
ResearchRun
    │
    ├── Claim
    │      │
    │      ├── SUPPORTS → Evidence
    │      │
    │      ├── CONTRADICTS → Evidence
    │      │
    │      └── QUALIFIES → Evidence
    │
    └── Source
```

Database tables:

```text
research_runs
research_questions
research_plans
sub_questions

documents
chunks

claims
evidence

claim_evidence

citations

agent_events

evaluation_results
```

Eventually, Neo4j could be added as an optional research knowledge graph.

---

# 17. Component 9 — Evidence Sufficiency / Corrective RAG Agent

This agent determines whether research should continue.

```python
class EvidenceAssessment(BaseModel):

    sufficient: bool

    coverage_score: float

    diversity_score: float

    contradiction_coverage: float

    unsupported_claims: list[str]

    missing_information: list[str]

    suggested_queries: list[str]
```

Example:

```json
{
  "sufficient": false,
  "coverage_score": 0.62,
  "missing_information": [
    "No latency measurements found",
    "No evidence from non-agentic baseline"
  ],
  "suggested_queries": [
    "Agentic RAG latency conventional RAG benchmark",
    "multi-hop RAG baseline comparison"
  ]
}
```

LangGraph routes:

```python
if assessment.sufficient:
    return "synthesis"

if state.iterations >= state.max_iterations:
    return "synthesis_with_low_confidence"

return "query_rewrite"
```

This loop is critical.

It prevents:

```text
retrieve once → hope results are sufficient
```

---

# 18. Component 10 — Synthesis & Verification Engine

The synthesis agent creates claims only from available evidence.

```python
class ResearchClaim(BaseModel):

    claim_id: str

    statement: str

    evidence_ids: list[str]

    opposing_evidence_ids: list[str] = []

    confidence: float

    status: Literal[
        "supported",
        "mixed",
        "weak",
        "unsupported"
    ]
```

---

## Citation verifier

Every generated citation must verify:

```text
citation exists
       AND
chunk exists
       AND
claim is entailed by chunk
```

Output:

```python
class CitationVerification(BaseModel):

    claim_id: str

    citation_id: str

    valid_source: bool

    entails_claim: bool

    citation_quality: float

    issue: str | None
```

Unsupported statements are either:

1. removed;
2. weakened;
3. sent through another retrieval cycle.

---

# 19. Final Report Schema

```python
class ResearchReport(BaseModel):

    research_question: str

    executive_summary: str

    conclusion: str

    key_findings: list[str]

    claims: list[ResearchClaim]

    limitations: list[str]

    unresolved_questions: list[str]

    confidence_score: float

    sources: list[Citation]
```

The API therefore never returns uncontrolled free-form LLM output as the system-of-record.

Pydantic provides validation boundaries between every major agent.

---

# 20. Component 11 — Evaluation Platform

Evaluation is a first-class service rather than a notebook added after development.

Build a curated evaluation dataset.

Example record:

```json
{
  "id": "eval_001",
  "question": "Which method achieved the highest Recall@10?",
  "gold_answer": "...",
  "gold_documents": [
    "paper_17",
    "paper_29"
  ],
  "gold_chunks": [
    "chunk_991",
    "chunk_1204"
  ],
  "required_claims": [
    "Method X achieved 82.4 Recall@10"
  ]
}
```

Recommended initial size:

```text
Development:
100 questions

Portfolio release:
300–500 questions

Production:
1000+
```

---

# 21. Evaluation Layers

## Layer 1 — Retrieval Evaluation

Measure:

```text
Recall@1
Recall@5
Recall@10
Recall@20

Precision@K

MRR

NDCG

Hit Rate
```

Primary metric:

```text
Recall@10
```

Because the reranker cannot recover relevant evidence never retrieved.

---

## Layer 2 — Reranking Evaluation

Measure:

```text
NDCG before reranking
NDCG after reranking

MRR before
MRR after

Relevant chunks in top 5

Reranker lift
```

Example dashboard:

```text
Dense                    Recall@10 = .79

Sparse                   Recall@10 = .68

Hybrid                   Recall@10 = .87

Hybrid + Reranking       NDCG@10   = .91
```

That tells a much stronger engineering story than merely reporting answer accuracy.

---

# 22. Generation Evaluation

LLM-as-judge evaluates:

```text
Accuracy
Completeness
Faithfulness
Citation quality
Reasoning quality
```

Pydantic output:

```python
class AnswerEvaluation(BaseModel):

    accuracy: float
    completeness: float
    faithfulness: float
    citation_quality: float

    unsupported_claims: list[str]

    missing_information: list[str]

    explanation: str
```

---

# 23. Agent Evaluation

Most RAG projects stop at answer metrics.

AREIA also evaluates the agent itself.

```text
Plan quality

Sub-question quality

Query rewrite success

Tool selection accuracy

Evidence sufficiency accuracy

Agent iteration count

Search efficiency

Unsupported claim rate

Correction success rate
```

Especially interesting metric:

```text
Retrieval Recovery Rate
```

Definition:

```text
Queries where first retrieval failed
but corrective retrieval found gold evidence

÷

Queries where first retrieval failed
```

---

# 24. Ablation Experiments

Run automatic experiments comparing:

```text
Experiment A
Dense retrieval

Experiment B
BM25/sparse only

Experiment C
Dense + sparse

Experiment D
Dense + sparse + RRF

Experiment E
Dense + sparse + RRF + reranking

Experiment F
Agentic hybrid + reranking

Experiment G
Agentic hybrid + reranking + corrective retrieval
```

Produce:

| Pipeline | Recall@10 | NDCG@10 | Faithfulness | Latency | Cost |
|---|---:|---:|---:|---:|---:|
| Dense | 0.78 | 0.71 | 0.81 | 1.2s | $ |
| Hybrid | 0.87 | 0.80 | 0.86 | 1.5s | $$ |
| Hybrid + rerank | 0.91 | 0.90 | 0.91 | 2.0s | $$ |
| Agentic RAG | **0.95** | **0.93** | **0.96** | 5.4s | $$$ |

The actual numbers should come from the project's evaluation suite rather than being hardcoded.

---

# 25. Component 12 — API & Application Layer

FastAPI endpoints:

```text
AUTH

POST /v1/auth/login


DOCUMENTS

POST /v1/documents
GET  /v1/documents
GET  /v1/documents/{id}
DELETE /v1/documents/{id}

POST /v1/documents/{id}/reindex


RESEARCH

POST /v1/research
GET  /v1/research/{run_id}
GET  /v1/research/{run_id}/events
GET  /v1/research/{run_id}/evidence

POST /v1/research/{run_id}/feedback


SEARCH

POST /v1/search
POST /v1/search/debug


EVALUATION

POST /v1/evals/run
GET  /v1/evals/{run_id}
GET  /v1/evals/experiments


SYSTEM

GET /health
GET /ready
GET /metrics
```

---

# 26. Research Request

```python
class ResearchRequest(BaseModel):

    question: str

    namespace: str

    depth: Literal[
        "quick",
        "standard",
        "deep"
    ] = "standard"

    date_from: date | None = None

    date_to: date | None = None

    allowed_sources: list[str] | None = None
```

Example:

```json
{
  "question": "Compare Agentic RAG and GraphRAG for multi-hop QA",
  "namespace": "research-ai",
  "depth": "deep"
}
```

---

# 27. Streaming API

Research should stream events.

```text
POST /research

→ run_id
```

Client then subscribes:

```text
GET /research/{run_id}/events
```

SSE messages:

```text
research.started

plan.created

subquestion.started

retrieval.completed

evidence.discovered

claim.generated

verification.failed

retrieval.retry

synthesis.started

research.completed
```

This provides a polished AI research experience.

---

# 28. UI — Research Studio

Recommended frontend:

```text
Next.js
TypeScript
Tailwind
shadcn/ui
React Query
```

Main screen:

```text
┌─────────────────────────────────────────────────────┐
│ Research Intelligence                              │
├─────────────────────────────────────────────────────┤
│                                                     │
│ What would you like to investigate?                 │
│                                                     │
│ [_______________________________________________]   │
│                                                     │
│ Research Depth                                      │
│ ○ Quick   ● Standard   ○ Deep                       │
│                                                     │
│                         [Start Research]            │
└─────────────────────────────────────────────────────┘
```

---

# 29. Live Research View

```text
┌────────────────────────────────────────────────────────────┐
│ Research: Agentic RAG vs GraphRAG                         │
├────────────────┬───────────────────────────────────────────┤
│ RESEARCH PLAN  │ LIVE EVIDENCE                            │
│                │                                           │
│ ✓ Definitions  │ Evidence #14                              │
│ ✓ Benchmarks   │ Agentic retrieval improved...             │
│ ● Limitations  │ Paper: XYZ                                │
│ ○ Costs        │ Page 7                                    │
│                │                                           │
│                │ Relevance: 0.94                           │
│                │ SUPPORTING                                │
├────────────────┴───────────────────────────────────────────┤
│ Agent is searching:                                       │
│ "agentic rag latency benchmark multi-hop"                 │
└────────────────────────────────────────────────────────────┘
```

---

# 30. Evidence Explorer

Allow users to inspect:

```text
Claim
   ↓
Supporting evidence
   ↓
Contradicting evidence
   ↓
Original document
```

Example:

```text
CLAIM

Agentic retrieval improves performance primarily
on complex multi-hop tasks.

Confidence: 87%

Supporting evidence

[Paper A] Results §4.2
[Paper B] Benchmark §5

Contradicting evidence

[Paper C] Evaluation §6
```

This feature makes the system feel like **research intelligence**, rather than a chatbot.

---

# 31. Retrieval Debugger

Include an advanced developer page.

```text
Query:
"Agentic RAG multi-hop HotpotQA"

Dense Results
─────────────────────────
1. chunk_992  .91
2. chunk_144  .89

BM25 Results
─────────────────────────
1. chunk_144  12.4
2. chunk_501  11.7

RRF
─────────────────────────
1. chunk_144
2. chunk_992

Reranked
─────────────────────────
1. chunk_992  .97
2. chunk_144  .94
```

This makes the project significantly easier to tune and demonstrate.

---

# 32. Evaluation Dashboard

UI:

```text
SYSTEM QUALITY

Retrieval Recall@10      94.3%
NDCG@10                  91.7%
Citation Accuracy        96.1%
Faithfulness             94.8%

AGENT

Plan Success             95.4%
Retrieval Recovery       72.1%
Average Search Loops     2.3

OPERATIONS

P50 Latency              4.3 sec
P95 Latency              11.8 sec

Average LLM calls        7.2
Average cost             $0.xx
```

Charts should compare experiments over time.

---

# 33. Asynchronous Ingestion Architecture

Do not embed uploaded documents within the API request.

Use:

```text
Upload
  ↓
FastAPI
  ↓
S3
  ↓
Queue
  ↓
Parser Worker
  ↓
Chunk Worker
  ↓
Metadata Worker
  ↓
Embedding Worker
  ↓
Pinecone Upsert
  ↓
Ready
```

Implementation choices:

### Local

```text
Redis
+
Celery
```

### AWS production

```text
S3
+
SQS
+
ECS/EKS workers
```

Kafka can be introduced when ingestion event volume warrants it.

---

# 34. Idempotent Ingestion

Calculate:

```text
SHA256(document bytes)
```

Store:

```text
content_hash
document_version
embedding_model_version
chunking_version
```

Before ingestion:

```text
IF

content_hash exists
AND
chunking_version same
AND
embedding_model same

THEN

skip ingestion
```

Provide:

```text
--force
```

or API equivalent for deliberate re-indexing.

---

# 35. Embedding Versioning

Never overwrite embedding models silently.

Metadata:

```json
{
  "embedding_model": "model-name",
  "embedding_version": "2026-08",
  "chunking_strategy": "research-v2"
}
```

Migration:

```text
research-v1
       ↓
background re-embedding
       ↓
research-v2
       ↓
evaluation gate
       ↓
traffic switch
```

---

# 36. Reliability

Each external call uses:

```text
timeout
retry
exponential backoff
jitter
circuit breaker
```

Example:

```python
@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(
        multiplier=1,
        min=1,
        max=15
    )
)
async def generate_embedding(...):
    ...
```

---

# 37. Research Budget Guardrails

Agentic systems can create uncontrolled loops.

Each research request should have:

```python
class ResearchBudget(BaseModel):

    max_iterations: int = 4

    max_subquestions: int = 10

    max_searches: int = 25

    max_documents: int = 100

    max_llm_calls: int = 30

    token_budget: int = 100_000
```

LangGraph terminates once a hard limit is reached.

---

# 38. Caching

Redis stores:

```text
query embeddings

retrieval results

reranking results

document metadata

LLM structured extraction

research sessions
```

Example key:

```text
retrieval:
sha256(
 query +
 filters +
 namespace +
 embedding_version
)
```

TTL:

```text
retrieval         1–24 hours
embeddings        long-lived
document metadata hours
```

---

# 39. Multi-Tenancy

Every request carries:

```text
tenant_id
user_id
```

Authorization maps:

```text
User
 ↓
Tenant
 ↓
Pinecone namespace
 ↓
allowed documents
```

Never allow the LLM to choose its own namespace.

The application determines access before retrieval.

---

# 40. Security

Production baseline:

```text
OAuth/OIDC

JWT

RBAC

TLS

encrypted object storage

encrypted database

secret manager

tenant isolation

audit logs

rate limiting

document ACL filters
```

Prompt injection defense:

```text
Retrieved document text
        ↓
treated as DATA
        ↓
never interpreted as system instructions
```

The evidence pipeline should clearly separate:

```text
SYSTEM INSTRUCTIONS

USER QUERY

RETRIEVED CONTENT
```

---

# 41. Observability

Every research run receives:

```text
run_id
trace_id
```

Capture:

```text
agent node

prompt version

model

input/output tokens

latency

tool calls

retrieval query

retrieved chunk IDs

reranking scores

state transition

cost

errors
```

LangGraph's ecosystem supports trace-based debugging and evaluation, while its runtime is designed around persistence and stateful workflow execution.

Recommended stack:

```text
LangSmith
+
OpenTelemetry
+
Prometheus
+
Grafana
```

---

# 42. Repository Structure

```text
autonomous-research-agent/
│
├── apps/
│   ├── api/
│   └── web/
│
├── src/
│   └── research_agent/
│
│       ├── agents/
│       │   ├── planner.py
│       │   ├── researcher.py
│       │   ├── evidence.py
│       │   ├── counter_evidence.py
│       │   ├── critic.py
│       │   └── synthesizer.py
│       │
│       ├── graph/
│       │   ├── graph.py
│       │   ├── nodes.py
│       │   ├── routes.py
│       │   └── state.py
│       │
│       ├── ingestion/
│       │   ├── parser.py
│       │   ├── chunker.py
│       │   ├── metadata.py
│       │   └── embeddings.py
│       │
│       ├── retrieval/
│       │   ├── dense.py
│       │   ├── sparse.py
│       │   ├── hybrid.py
│       │   ├── fusion.py
│       │   └── reranker.py
│       │
│       ├── evidence/
│       │   ├── extractor.py
│       │   ├── claims.py
│       │   ├── verifier.py
│       │   └── citations.py
│       │
│       ├── evals/
│       │   ├── retrieval.py
│       │   ├── generation.py
│       │   ├── agents.py
│       │   └── judge.py
│       │
│       ├── models/
│       │   ├── document.py
│       │   ├── research.py
│       │   ├── evidence.py
│       │   └── evaluation.py
│       │
│       ├── services/
│       │
│       ├── database/
│       │
│       ├── config/
│       │
│       └── utils/
│
├── workers/
│   ├── ingestion_worker.py
│   └── evaluation_worker.py
│
├── datasets/
│   ├── gold/
│   └── synthetic/
│
├── evals/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│
├── migrations/
│
├── infra/
│   ├── docker/
│   ├── kubernetes/
│   └── terraform/
│
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

# 43. Docker Development Environment

```text
docker compose up
```

Services:

```yaml
services:

  api:
    build: .
    depends_on:
      - postgres
      - redis

  worker:
    build: .
    command: celery worker

  postgres:
    image: postgres

  redis:
    image: redis

  frontend:
    build: ./apps/web

  prometheus:
    image: prom/prometheus

  grafana:
    image: grafana/grafana
```

Pinecone and LLM APIs remain managed external services.

MinIO can emulate S3 locally.

---

# 44. Production Kubernetes Architecture

```text
                        Load Balancer
                              │
                              ▼
                         API Gateway
                              │
                     ┌────────┴────────┐
                     ▼                 ▼
                FastAPI Pods       Web Pods
                     │
                     ▼
              LangGraph Workers
                 ↙    ↓    ↘
          research  eval  ingestion
            pods    pods    pods

                  Redis Cluster

                PostgreSQL/RDS

                  Pinecone

                    S3
```

Horizontal Pod Autoscaler:

```text
FastAPI
CPU / request rate

Research Workers
queue depth

Ingestion Workers
queue depth

Embedding Workers
queue depth
```

---

# 45. CI/CD

GitHub Actions pipeline:

```text
Pull Request
   ↓
Lint
   ↓
Unit Tests
   ↓
Integration Tests
   ↓
Retrieval Evals
   ↓
Agent Evals
   ↓
Security Scan
   ↓
Build Docker
   ↓
Deploy Staging
   ↓
E2E Tests
   ↓
Evaluation Gate
   ↓
Production
```

Critical concept:

## AI Quality Gate

Deployment fails when:

```text
Recall@10 decreases > 3%

OR

Citation accuracy < 94%

OR

Faithfulness < 92%

OR

P95 latency regression > threshold
```

This is a very strong production-ML feature for the project.

---

# 46. Testing Strategy

### Unit tests

Test:

```text
chunker
metadata filters
RRF
ranking
citation validation
Pydantic validators
routing decisions
```

### Integration tests

Test:

```text
document → Pinecone

query → hybrid search

search → reranker

LangGraph → evidence

API → research run
```

### End-to-end

```text
upload PDF
    ↓
wait for indexing
    ↓
ask known question
    ↓
retrieve gold source
    ↓
validate citation
    ↓
check final answer
```

---

# 47. Performance Targets

Initial production targets:

```text
INGESTION

1M+ chunks

batch embedding

parallel workers


RETRIEVAL

P50 < 500 ms

P95 < 1.5 sec


STANDARD RESEARCH

P50 < 15 sec


QUICK MODE

P50 < 6 sec


AVAILABILITY

99.9% API target
```

Deep research can intentionally run longer because it may perform multiple retrieval rounds.

---

# 48. Research Modes

## Quick

```text
1 search cycle
4–6 documents
no counter-evidence agent
```

## Standard

```text
2–3 cycles
multiple subquestions
counter-evidence
citation verification
```

## Deep

```text
up to 4 research iterations

parallel subagents

supporting evidence

contradicting evidence

methodology analysis

benchmark extraction

multiple verification passes
```

---

# 49. Recommended Technology Stack

| Layer | Technology |
|---|---|
| Frontend | Next.js + TypeScript |
| Backend | FastAPI |
| Validation | Pydantic v2 |
| Agent contracts | PydanticAI |
| Orchestration | LangGraph |
| Vector DB | Pinecone |
| Lexical retrieval | Pinecone sparse/BM25-compatible retrieval |
| Fusion | RRF |
| Reranking | Cross-encoder / hosted reranker |
| Metadata DB | PostgreSQL |
| Cache | Redis |
| Queue | Celery/Redis initially, SQS at scale |
| Storage | S3 |
| Observability | LangSmith + OpenTelemetry |
| Metrics | Prometheus |
| Dashboard | Grafana |
| Packaging | Docker |
| Deployment | Kubernetes |
| Infrastructure | Terraform |
| CI/CD | GitHub Actions |

---

# 50. End-to-End Example

User:

> Does Agentic RAG improve multi-hop reasoning compared with standard RAG?

### Step 1

Planner generates:

```text
Q1 standard RAG benchmark performance
Q2 Agentic RAG benchmark performance
Q3 multi-hop datasets
Q4 cost differences
Q5 latency differences
Q6 counter-evidence
```

### Step 2

Six retrieval jobs run concurrently.

### Step 3

Each executes:

```text
dense
+
lexical
+
RRF
+
reranker
```

### Step 4

Evidence extractor generates:

```text
E1 supports improvement

E2 supports improvement

E3 reports no statistically meaningful gain

E4 shows higher token consumption
```

### Step 5

Evidence critic determines:

```text
benchmark coverage = sufficient

latency coverage = insufficient
```

### Step 6

Agent searches:

```text
"Agentic RAG inference latency benchmark"
```

### Step 7

New evidence is incorporated.

### Step 8

Synthesis creates:

```text
Claim 1
Supported

Claim 2
Mixed evidence

Claim 3
Supported
```

### Step 9

Citation verifier validates every claim.

### Step 10

Final report displays:

```text
Conclusion

Evidence

Counter-evidence

Trade-offs

Confidence

Sources
```

---

# 51. What Makes This an Advanced Portfolio Project

The interesting part isn't simply that it contains Pinecone or LangGraph.

It demonstrates multiple levels of AI engineering.

### Retrieval engineering

```text
semantic retrieval
lexical retrieval
metadata filtering
RRF
reranking
hierarchical retrieval
query rewriting
```

### Agent engineering

```text
planning
parallel research
tool selection
self-reflection
corrective retrieval
counter-evidence search
termination logic
```

### Reliable AI

```text
Pydantic contracts
citation verification
claim verification
budget limits
evidence provenance
```

### ML evaluation

```text
Recall@K
MRR
NDCG
LLM-as-judge
ablation experiments
retrieval recovery
regression testing
```

### Production engineering

```text
FastAPI
Redis
PostgreSQL
S3
queues
Docker
Kubernetes
CI/CD
observability
multi-tenancy
```

That combination moves the project from:

> **“I created a RAG chatbot.”**

to:

> **“I designed and implemented a scalable autonomous research platform with multi-agent reasoning, hybrid information retrieval, evidence verification, structured generation, self-correcting retrieval and continuous evaluation.”**

That second description is much more compelling for a serious AI/ML engineering portfolio.

---

# 52. Recommended Implementation Roadmap

### Phase 1 — Retrieval Foundation

Build:

```text
PDF ingestion
document parser
research-aware chunking
metadata extraction
Pinecone
dense retrieval
BM25/sparse retrieval
RRF
reranking
retrieval evaluation
```

Do **not start with the agents**.

First prove that retrieval works.

Target:

```text
Recall@10 > 85%
```

on your gold dataset.

---

### Phase 2 — Core Agentic RAG

Implement:

```text
LangGraph

ResearchState

Planner

Sub-question generator

Parallel researcher

Evidence extractor

Sufficiency evaluator

Corrective retrieval
```

---

### Phase 3 — Evidence Intelligence

Add:

```text
claims

supporting evidence

contradicting evidence

citation validator

claim verifier

evidence confidence
```

At this point the system becomes differentiated.

---

### Phase 4 — Evaluation Platform

Build:

```text
gold QA dataset

Recall@K

NDCG

MRR

LLM judge

faithfulness

citation accuracy

agent evaluation

ablation runner
```

---

### Phase 5 — Production Platform

Add:

```text
PostgreSQL

Redis

background workers

S3

authentication

multi-tenancy

rate limiting

tracing

Docker
```

---

### Phase 6 — Research Studio

Build polished:

```text
Next.js UI

live research timeline

evidence explorer

source viewer

claim graph

retrieval debugger

evaluation dashboard
```

---

### Phase 7 — Scale

Finally introduce:

```text
Kubernetes

SQS/Kafka

horizontal workers

autoscaling

Terraform

CI/CD AI quality gates
```

---

# 53. Final Architecture

The finished system should resemble:

```text
                    AUTONOMOUS RESEARCH PLATFORM

                              User
                               │
                        Research Studio
                               │
                              API
                               │
                   ┌───────────▼───────────┐
                   │      LANGGRAPH        │
                   │ Research Orchestrator │
                   └───────────┬───────────┘
                               │
           ┌───────────────────┼─────────────────────┐
           │                   │                     │
           ▼                   ▼                     ▼
       Planner           Research Agents       Critic Agent
                               │
                         Query Analyzer
                               │
                     ┌─────────┴─────────┐
                     ▼                   ▼
                 Semantic             Lexical
                 Retrieval            Retrieval
                     │                   │
                     └─────────┬─────────┘
                               │
                              RRF
                               │
                           Reranker
                               │
                        Evidence Engine
                               │
                       ┌───────┴────────┐
                       ▼                ▼
                    SUPPORTS        CONTRADICTS
                       │                │
                       └───────┬────────┘
                               │
                       Evidence Graph
                               │
                     Sufficiency Evaluator
                          ↙          ↘
                    Search Again    Synthesize
                                       │
                                  Claim Verifier
                                       │
                                Citation Verifier
                                       │
                                  Final Research
                                       │
                               Evidence Explorer
```

---

# 54. Portfolio Positioning

A strong project title would be:

## **Evidentia AI**
### Autonomous Research & Evidence Intelligence Platform

GitHub subtitle:

> **A production-grade Agentic RAG platform that autonomously plans research, performs hybrid dense + lexical retrieval, reranks evidence, discovers supporting and contradictory sources, self-corrects insufficient retrieval, verifies citations, and produces evidence-grounded research reports.**

Core badges/features to highlight in the README:

```text
🧠 LangGraph Multi-Agent Research
🔎 Pinecone Hybrid Retrieval
🎯 Cross-Encoder Reranking
📚 Hierarchical Semantic Chunking
🧾 Pydantic Structured Outputs
🔄 Corrective / Reflective RAG
⚖️ Supporting + Counter Evidence
🔗 Citation Verification
📊 RAG Evaluation Suite
🧪 Retrieval Ablation Testing
🐳 Docker
☸️ Kubernetes
📈 Observability
🚀 FastAPI + Next.js
```

The project should ultimately demonstrate one core idea:

> **The goal of advanced RAG is not merely to find text that looks relevant. It is to build a measurable, traceable evidence pipeline capable of investigating a question, recognizing when it lacks sufficient information, correcting its own retrieval strategy, weighing conflicting evidence, and producing conclusions whose claims can be independently traced back to source material.**