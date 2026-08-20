"""Async SQLite access layer and the document/chunk repositories.

Phase 5 swaps this for PostgreSQL; the repository interfaces are the seam, so nothing
above `storage/` imports `aiosqlite` directly.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import aiosqlite

from evidentia.models.document import Chunk, ChunkLevel, DocumentType, ParsedDocument
from evidentia.storage.schema import SCHEMA, SCHEMA_VERSION

#: FTS5 treats these as syntax; a raw user query containing them raises OperationalError.
_FTS_TOKEN = re.compile(r"[A-Za-z0-9_@#.\-/]+")


def to_fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    Every term is double-quoted so punctuation-heavy tokens like `Recall@10` are treated
    as literals rather than operators. Terms are OR-ed: BM25 ranking, not filtering, is
    what decides relevance.
    """
    terms = [term for term in _FTS_TOKEN.findall(text) if len(term) > 1 or term.isalnum()]
    if not terms:
        return ""
    quoted = [f'"{term.replace(chr(34), "")}"' for term in terms]
    return " OR ".join(quoted)


class Database:
    """Owns the connection and schema lifecycle."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._connection: aiosqlite.Connection | None = None

    @property
    def connection(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("Database is not connected; use `async with Database(...)`")
        return self._connection

    async def connect(self) -> Self:
        if self._connection is not None:
            return self
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = await aiosqlite.connect(self.path)
        self._connection.row_factory = aiosqlite.Row
        await self._connection.executescript(SCHEMA)
        await self._connection.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        await self._connection.commit()
        return self

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()
            self._connection = None

    async def __aenter__(self) -> Self:
        return await self.connect()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        connection = self.connection
        try:
            yield connection
        except Exception:
            await connection.rollback()
            raise
        else:
            await connection.commit()

    async def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[aiosqlite.Row]:
        async with self.connection.execute(sql, params) as cursor:
            return list(await cursor.fetchall())

    async def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> aiosqlite.Row | None:
        async with self.connection.execute(sql, params) as cursor:
            return await cursor.fetchone()


class DocumentRepository:
    """Document records and the §34 idempotency check."""

    def __init__(self, database: Database) -> None:
        self.db = database

    async def find_identical(
        self,
        *,
        namespace: str,
        content_hash: str,
        chunking_version: str,
        embedding_model: str,
        embedding_version: str,
    ) -> str | None:
        """Return an existing document_id when re-ingestion would be a no-op (§34)."""
        row = await self.db.fetch_one(
            """
            SELECT document_id FROM documents
            WHERE namespace = ? AND content_hash = ? AND chunking_version = ?
              AND embedding_model = ? AND embedding_version = ?
            """,
            (namespace, content_hash, chunking_version, embedding_model, embedding_version),
        )
        return str(row["document_id"]) if row else None

    async def upsert(
        self,
        document: ParsedDocument,
        *,
        namespace: str,
        chunking_version: str,
        embedding_model: str,
        embedding_version: str,
        status: str = "queued",
        blob_uri: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        async with self.db.transaction() as connection:
            await connection.execute(
                """
                INSERT INTO documents (
                    document_id, namespace, source_uri, content_hash, document_type, title,
                    page_count, status, chunking_version, embedding_model, embedding_version,
                    metadata_json, blob_uri
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (document_id) DO UPDATE SET
                    status = excluded.status,
                    title = excluded.title,
                    metadata_json = excluded.metadata_json,
                    blob_uri = excluded.blob_uri,
                    updated_at = datetime('now')
                """,
                (
                    document.document_id,
                    namespace,
                    document.source_uri,
                    document.content_hash,
                    str(document.document_type),
                    document.title,
                    document.page_count,
                    status,
                    chunking_version,
                    embedding_model,
                    embedding_version,
                    json.dumps(metadata) if metadata else None,
                    blob_uri,
                ),
            )

    async def set_status(self, document_id: str, status: str, error: str | None = None) -> None:
        async with self.db.transaction() as connection:
            await connection.execute(
                "UPDATE documents SET status = ?, error = ?, updated_at = datetime('now')"
                " WHERE document_id = ?",
                (status, error, document_id),
            )

    async def set_metadata(self, document_id: str, metadata: dict[str, Any]) -> None:
        async with self.db.transaction() as connection:
            await connection.execute(
                "UPDATE documents SET metadata_json = ?, updated_at = datetime('now')"
                " WHERE document_id = ?",
                (json.dumps(metadata), document_id),
            )

    async def get(self, document_id: str) -> dict[str, Any] | None:
        row = await self.db.fetch_one(
            "SELECT * FROM documents WHERE document_id = ?", (document_id,)
        )
        return dict(row) if row else None

    async def list(
        self, *, namespace: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        if namespace is None:
            rows = await self.db.fetch_all(
                "SELECT * FROM documents ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        else:
            rows = await self.db.fetch_all(
                "SELECT * FROM documents WHERE namespace = ?"
                " ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (namespace, limit, offset),
            )
        return [dict(row) for row in rows]

    async def resolve_references(
        self, references: Sequence[str], *, namespace: str
    ) -> dict[str, str]:
        """Map gold-dataset document references to document ids.

        A reference may be a document id, a full source URI, or a bare filename, so gold
        datasets can be authored against file names rather than generated identifiers.
        """
        if not references:
            return {}
        rows = await self.db.fetch_all(
            "SELECT document_id, source_uri FROM documents WHERE namespace = ?",
            (namespace,),
        )
        by_id = {str(row["document_id"]): str(row["document_id"]) for row in rows}
        by_uri = {str(row["source_uri"]): str(row["document_id"]) for row in rows}
        by_name = {
            str(row["source_uri"]).rsplit("/", 1)[-1]: str(row["document_id"]) for row in rows
        }

        resolved: dict[str, str] = {}
        for reference in references:
            match = by_id.get(reference) or by_uri.get(reference) or by_name.get(reference)
            if match is not None:
                resolved[reference] = match
        return resolved

    async def delete(self, document_id: str) -> bool:
        async with self.db.transaction() as connection:
            cursor = await connection.execute(
                "DELETE FROM documents WHERE document_id = ?", (document_id,)
            )
            return cursor.rowcount > 0


class ChunkRepository:
    """Chunk persistence plus the BM25 lexical retriever (§9)."""

    def __init__(self, database: Database) -> None:
        self.db = database

    async def insert_many(self, chunks: Sequence[Chunk], *, namespace: str) -> int:
        if not chunks:
            return 0
        async with self.db.transaction() as connection:
            await connection.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, document_id, namespace, parent_chunk_id, level, text,
                    token_count, section, subsection, section_id, page_number,
                    chunk_index, block_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        namespace,
                        chunk.parent_chunk_id,
                        str(chunk.level),
                        chunk.text,
                        chunk.token_count,
                        chunk.section,
                        chunk.subsection,
                        chunk.section_id,
                        chunk.page_number,
                        chunk.chunk_index,
                        json.dumps(chunk.block_ids),
                    )
                    for chunk in chunks
                ],
            )
        return len(chunks)

    @staticmethod
    def _to_chunk(row: aiosqlite.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            parent_chunk_id=row["parent_chunk_id"],
            level=ChunkLevel(row["level"]),
            text=row["text"],
            token_count=row["token_count"],
            section=row["section"],
            subsection=row["subsection"],
            section_id=row["section_id"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            block_ids=json.loads(row["block_ids_json"]) if row["block_ids_json"] else [],
        )

    async def get(self, chunk_id: str) -> Chunk | None:
        row = await self.db.fetch_one("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,))
        return self._to_chunk(row) if row else None

    async def get_many(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = await self.db.fetch_all(
            f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", list(chunk_ids)
        )
        by_id = {row["chunk_id"]: self._to_chunk(row) for row in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def get_parent(self, chunk_id: str) -> Chunk | None:
        """Expand a retrieval chunk to its parent for context (§6)."""
        row = await self.db.fetch_one(
            """
            SELECT parent.* FROM chunks child
            JOIN chunks parent ON parent.chunk_id = child.parent_chunk_id
            WHERE child.chunk_id = ?
            """,
            (chunk_id,),
        )
        return self._to_chunk(row) if row else None

    async def list_by_document(
        self, document_id: str, *, level: ChunkLevel | None = None
    ) -> list[Chunk]:
        if level is None:
            rows = await self.db.fetch_all(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (document_id,),
            )
        else:
            rows = await self.db.fetch_all(
                "SELECT * FROM chunks WHERE document_id = ? AND level = ? ORDER BY chunk_index",
                (document_id, str(level)),
            )
        return [self._to_chunk(row) for row in rows]

    async def count(self, *, namespace: str | None = None, level: ChunkLevel | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if level is not None:
            clauses.append("level = ?")
            params.append(str(level))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        row = await self.db.fetch_one(f"SELECT COUNT(*) AS n FROM chunks{where}", params)
        return int(row["n"]) if row else 0

    async def find_containing(
        self, snippet: str, *, namespace: str, level: ChunkLevel = ChunkLevel.RETRIEVAL
    ) -> list[str]:
        """Chunk ids whose text literally contains `snippet`.

        Used to resolve `gold_snippets` into relevance labels that survive re-chunking.
        """
        cleaned = " ".join(snippet.split())
        if not cleaned:
            return []
        rows = await self.db.fetch_all(
            "SELECT chunk_id FROM chunks WHERE namespace = ? AND level = ? AND text LIKE ?",
            (namespace, str(level), f"%{cleaned}%"),
        )
        return [str(row["chunk_id"]) for row in rows]

    async def document_ids_for(self, chunk_ids: Sequence[str]) -> dict[str, str]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = await self.db.fetch_all(
            f"SELECT chunk_id, document_id FROM chunks WHERE chunk_id IN ({placeholders})",
            list(chunk_ids),
        )
        return {str(row["chunk_id"]): str(row["document_id"]) for row in rows}

    async def search_bm25(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int = 30,
        document_ids: Sequence[str] | None = None,
        sections: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Lexical retrieval over retrieval-level chunks.

        Returns `(chunk_id, score)` ordered best-first. SQLite's `bm25()` is negative
        (more negative = better), so it is negated here to make higher = better,
        matching the dense retriever's convention.
        """
        match_expression = to_fts_query(query)
        if not match_expression:
            return []

        clauses = [
            "chunks_fts MATCH ?",
            "c.namespace = ?",
            "c.level = ?",
        ]
        params: list[Any] = [match_expression, namespace, str(ChunkLevel.RETRIEVAL)]

        if document_ids:
            clauses.append(f"c.document_id IN ({','.join('?' for _ in document_ids)})")
            params.extend(document_ids)
        if sections:
            clauses.append(f"LOWER(c.section) IN ({','.join('?' for _ in sections)})")
            params.extend(section.lower() for section in sections)

        params.append(top_k)
        rows = await self.db.fetch_all(
            f"""
            SELECT c.chunk_id AS chunk_id, bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE {" AND ".join(clauses)}
            ORDER BY score
            LIMIT ?
            """,
            params,
        )
        return [(str(row["chunk_id"]), -float(row["score"])) for row in rows]


class MetadataRepository:
    """Reads the extracted `PaperMetadata` back off documents for filter construction."""

    def __init__(self, database: Database) -> None:
        self.db = database

    async def get(self, document_id: str) -> dict[str, Any] | None:
        row = await self.db.fetch_one(
            "SELECT metadata_json FROM documents WHERE document_id = ?", (document_id,)
        )
        if row is None or row["metadata_json"] is None:
            return None
        parsed: dict[str, Any] = json.loads(row["metadata_json"])
        return parsed

    async def get_many(self, document_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not document_ids:
            return {}
        placeholders = ",".join("?" for _ in document_ids)
        rows = await self.db.fetch_all(
            f"SELECT document_id, metadata_json, title, source_uri, document_type"
            f" FROM documents WHERE document_id IN ({placeholders})",
            list(document_ids),
        )
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            payload: dict[str, Any] = (
                json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            )
            payload.setdefault("title", row["title"])
            payload.setdefault("source_uri", row["source_uri"])
            payload.setdefault("document_type", DocumentType(row["document_type"]))
            result[str(row["document_id"])] = payload
        return result
