"""SQLite schema (design doc §16).

This is the evidence graph plus the document/chunk store. Postgres replaces it in the
deferred Phase 5; the table shapes are chosen to port across unchanged.

`chunks_fts` is an FTS5 external-content index over `chunks`, kept in sync by triggers.
It is the lexical half of hybrid retrieval (§9) — see CLAUDE.md for why BM25 lives here
rather than in a Pinecone sparse index.
"""

from __future__ import annotations

SCHEMA_VERSION = 1

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- ---------------------------------------------------------------- corpus

CREATE TABLE IF NOT EXISTS documents (
    document_id       TEXT PRIMARY KEY,
    namespace         TEXT NOT NULL DEFAULT 'default',
    source_uri        TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    document_type     TEXT NOT NULL,
    title             TEXT NOT NULL,
    page_count        INTEGER,
    status            TEXT NOT NULL DEFAULT 'queued',
    error             TEXT,
    -- §34/§35: the idempotency key is (content_hash, chunking_version, embedding_model).
    chunking_version  TEXT NOT NULL,
    embedding_model   TEXT NOT NULL,
    embedding_version TEXT NOT NULL,
    metadata_json     TEXT,
    blob_uri          TEXT,
    created_at        TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at        TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_identity
    ON documents (namespace, content_hash, chunking_version, embedding_model, embedding_version);
CREATE INDEX IF NOT EXISTS idx_documents_namespace ON documents (namespace);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (status);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents (document_id) ON DELETE CASCADE,
    namespace       TEXT NOT NULL DEFAULT 'default',
    parent_chunk_id TEXT,
    level           TEXT NOT NULL,
    text            TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    section         TEXT NOT NULL,
    subsection      TEXT,
    section_id      TEXT,
    page_number     INTEGER,
    chunk_index     INTEGER NOT NULL DEFAULT 0,
    block_ids_json  TEXT,
    embedded        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks (parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_level ON chunks (namespace, level);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5 (
    text,
    section,
    content='chunks',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, text, section) VALUES (new.rowid, new.text, new.section);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, text, section)
    VALUES ('delete', old.rowid, old.text, old.section);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_update AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, text, section)
    VALUES ('delete', old.rowid, old.text, old.section);
    INSERT INTO chunks_fts (rowid, text, section) VALUES (new.rowid, new.text, new.section);
END;

-- ---------------------------------------------------------------- research graph
-- Populated from M2/M3; created here so the schema is defined in one place.

CREATE TABLE IF NOT EXISTS research_runs (
    run_id        TEXT PRIMARY KEY,
    namespace     TEXT NOT NULL DEFAULT 'default',
    question      TEXT NOT NULL,
    depth         TEXT NOT NULL DEFAULT 'standard',
    status        TEXT NOT NULL DEFAULT 'planning',
    confidence    REAL NOT NULL DEFAULT 0.0,
    iterations    INTEGER NOT NULL DEFAULT 0,
    trace_id      TEXT,
    report_json   TEXT,
    budget_json   TEXT,
    error         TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_namespace ON research_runs (namespace, created_at);

CREATE TABLE IF NOT EXISTS research_plans (
    plan_id        TEXT PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES research_runs (run_id) ON DELETE CASCADE,
    interpretation TEXT,
    hypotheses_json TEXT,
    search_strategy TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sub_questions (
    sub_question_id TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES research_runs (run_id) ON DELETE CASCADE,
    question        TEXT NOT NULL,
    purpose         TEXT,
    priority        TEXT NOT NULL DEFAULT 'medium',
    evidence_types_json TEXT,
    completed       INTEGER NOT NULL DEFAULT 0,
    iteration       INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_sub_questions_run ON sub_questions (run_id);

CREATE TABLE IF NOT EXISTS claims (
    claim_id    TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES research_runs (run_id) ON DELETE CASCADE,
    statement   TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'unsupported',
    confidence  REAL NOT NULL DEFAULT 0.0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_claims_run ON claims (run_id);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id     TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES research_runs (run_id) ON DELETE CASCADE,
    chunk_id        TEXT,
    document_id     TEXT,
    claim           TEXT,
    supporting_text TEXT NOT NULL,
    evidence_type   TEXT NOT NULL DEFAULT 'neutral',
    relevance       REAL NOT NULL DEFAULT 0.0,
    source_quality  REAL NOT NULL DEFAULT 0.0,
    confidence      REAL NOT NULL DEFAULT 0.0,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_evidence_run ON evidence (run_id);

-- The §16 claim <-> evidence relation: SUPPORTS / CONTRADICTS / QUALIFIES.
CREATE TABLE IF NOT EXISTS claim_evidence (
    claim_id    TEXT NOT NULL REFERENCES claims (claim_id) ON DELETE CASCADE,
    evidence_id TEXT NOT NULL REFERENCES evidence (evidence_id) ON DELETE CASCADE,
    relation    TEXT NOT NULL,
    PRIMARY KEY (claim_id, evidence_id, relation)
);

CREATE TABLE IF NOT EXISTS citations (
    citation_id      TEXT PRIMARY KEY,
    run_id           TEXT NOT NULL REFERENCES research_runs (run_id) ON DELETE CASCADE,
    claim_id         TEXT,
    document_id      TEXT,
    chunk_id         TEXT,
    page             INTEGER,
    section          TEXT,
    source_uri       TEXT,
    valid_source     INTEGER NOT NULL DEFAULT 0,
    entails_claim    INTEGER NOT NULL DEFAULT 0,
    citation_quality REAL NOT NULL DEFAULT 0.0,
    issue            TEXT
);

CREATE INDEX IF NOT EXISTS idx_citations_run ON citations (run_id);

-- ---------------------------------------------------------------- observability (§41)

CREATE TABLE IF NOT EXISTS agent_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT,
    trace_id      TEXT,
    node          TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    model         TEXT,
    prompt_version TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    latency_ms    REAL,
    cost_usd      REAL,
    payload_json  TEXT,
    error         TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_agent_events_run ON agent_events (run_id, created_at);

CREATE TABLE IF NOT EXISTS evaluation_results (
    result_id     TEXT PRIMARY KEY,
    eval_run_id   TEXT NOT NULL,
    suite         TEXT NOT NULL,
    experiment    TEXT,
    question_id   TEXT,
    metric        TEXT NOT NULL,
    value         REAL NOT NULL,
    details_json  TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run ON evaluation_results (eval_run_id, suite);
CREATE INDEX IF NOT EXISTS idx_eval_results_experiment ON evaluation_results (experiment, metric);
"""
