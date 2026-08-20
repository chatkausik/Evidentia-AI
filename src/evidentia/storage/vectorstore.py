"""Vector store abstraction (design doc §8).

`PineconeStore` is the production implementation; `LocalStore` is a dependency-free
adapter with the same semantics so tests and offline development need no API key and no
network. Both honour the same subset of Pinecone's metadata filter language, which is
what keeps the two interchangeable in ablation runs.

Namespaces are the tenancy boundary (§8): document categories belong in metadata.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field

from evidentia.config import Settings
from evidentia.observability import TransientProviderError, get_logger, resilient

logger = get_logger(__name__)

Filter = Mapping[str, Any]


class VectorRecord(BaseModel):
    """One embedded retrieval chunk, ready for upsert."""

    chunk_id: str
    values: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorMatch(BaseModel):
    """A dense-retrieval hit."""

    chunk_id: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class VectorStore(Protocol):
    """The seam Phase 5 swaps behind."""

    async def ensure_ready(self, dimension: int) -> None: ...

    async def upsert(self, records: Sequence[VectorRecord], *, namespace: str) -> int: ...

    async def query(
        self,
        vector: Sequence[float],
        *,
        namespace: str,
        top_k: int = 30,
        metadata_filter: Filter | None = None,
    ) -> list[VectorMatch]: ...

    async def delete_document(self, document_id: str, *, namespace: str) -> int: ...

    async def count(self, *, namespace: str) -> int: ...

    async def close(self) -> None: ...


# --------------------------------------------------------------------- filter matching

_COMPARATORS = {
    "$eq": lambda value, expected: value == expected,
    "$ne": lambda value, expected: value != expected,
    "$gt": lambda value, expected: value is not None and value > expected,
    "$gte": lambda value, expected: value is not None and value >= expected,
    "$lt": lambda value, expected: value is not None and value < expected,
    "$lte": lambda value, expected: value is not None and value <= expected,
}


def matches_filter(metadata: Mapping[str, Any], metadata_filter: Filter | None) -> bool:
    """Evaluate Pinecone-style metadata filters locally.

    Supports `$eq/$ne/$gt/$gte/$lt/$lte/$in/$nin/$and/$or`, plus bare equality. Kept
    deliberately small — anything beyond this should be expressed as a Pinecone filter
    and exercised against the real store.
    """
    if not metadata_filter:
        return True

    for key, condition in metadata_filter.items():
        if key == "$and":
            if not all(matches_filter(metadata, sub) for sub in condition):
                return False
            continue
        if key == "$or":
            if not any(matches_filter(metadata, sub) for sub in condition):
                return False
            continue

        value = metadata.get(key)
        if not isinstance(condition, Mapping):
            # Bare equality; a list-valued field matches if it contains the value.
            if isinstance(value, list):
                if condition not in value:
                    return False
            elif value != condition:
                return False
            continue

        for operator, expected in condition.items():
            if operator == "$in":
                candidates = value if isinstance(value, list) else [value]
                if not any(candidate in expected for candidate in candidates):
                    return False
            elif operator == "$nin":
                candidates = value if isinstance(value, list) else [value]
                if any(candidate in expected for candidate in candidates):
                    return False
            elif operator in _COMPARATORS:
                try:
                    if not _COMPARATORS[operator](value, expected):
                        return False
                except TypeError:
                    return False
            else:
                raise ValueError(f"Unsupported metadata filter operator: {operator}")
    return True


# ------------------------------------------------------------------------- local store


class LocalStore:
    """In-process vector store backed by a numpy matrix, persisted to disk.

    Persistence matters because `evidentia ingest` and `evidentia search` are separate
    processes; an in-memory-only adapter would look correct in tests and be useless on
    the command line. Pass `path=None` for a purely in-memory instance.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._vectors: dict[str, dict[str, np.ndarray]] = {}
        self._metadata: dict[str, dict[str, dict[str, Any]]] = {}
        self._loaded: set[str] = set()

    # ---------------------------------------------------------------- persistence

    def _namespace_file(self, namespace: str) -> Path | None:
        if self.path is None:
            return None
        safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in namespace)
        return self.path / f"{safe}.npz"

    def _load(self, namespace: str) -> None:
        if namespace in self._loaded:
            return
        self._loaded.add(namespace)
        self._vectors.setdefault(namespace, {})
        self._metadata.setdefault(namespace, {})

        file = self._namespace_file(namespace)
        if file is None or not file.exists():
            return
        with np.load(file, allow_pickle=False) as payload:
            ids = [str(chunk_id) for chunk_id in payload["ids"]]
            matrix = payload["vectors"]
        meta_file = file.with_suffix(".json")
        metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        self._vectors[namespace] = {chunk_id: matrix[index] for index, chunk_id in enumerate(ids)}
        self._metadata[namespace] = metadata

    def _persist(self, namespace: str) -> None:
        file = self._namespace_file(namespace)
        if file is None:
            return
        file.parent.mkdir(parents=True, exist_ok=True)
        vectors = self._vectors.get(namespace, {})
        ids = list(vectors)
        matrix = (
            np.stack([vectors[chunk_id] for chunk_id in ids])
            if ids
            else np.zeros((0, 0), dtype=np.float32)
        )
        np.savez(file, ids=np.array(ids, dtype=object).astype(str), vectors=matrix)
        file.with_suffix(".json").write_text(json.dumps(self._metadata.get(namespace, {})))

    # ---------------------------------------------------------------- interface

    async def ensure_ready(self, dimension: int) -> None:
        return None

    async def upsert(self, records: Sequence[VectorRecord], *, namespace: str) -> int:
        if not records:
            return 0
        with self._lock:
            self._load(namespace)
            for record in records:
                self._vectors[namespace][record.chunk_id] = np.asarray(
                    record.values, dtype=np.float32
                )
                self._metadata[namespace][record.chunk_id] = dict(record.metadata)
            self._persist(namespace)
        return len(records)

    async def query(
        self,
        vector: Sequence[float],
        *,
        namespace: str,
        top_k: int = 30,
        metadata_filter: Filter | None = None,
    ) -> list[VectorMatch]:
        with self._lock:
            self._load(namespace)
            vectors = self._vectors.get(namespace, {})
            metadata = self._metadata.get(namespace, {})
            if not vectors:
                return []
            candidate_ids = [
                chunk_id
                for chunk_id in vectors
                if matches_filter(metadata.get(chunk_id, {}), metadata_filter)
            ]
            if not candidate_ids:
                return []
            matrix = np.stack([vectors[chunk_id] for chunk_id in candidate_ids])
            payloads = {chunk_id: dict(metadata.get(chunk_id, {})) for chunk_id in candidate_ids}

        query_vector = np.asarray(vector, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
        # Zero-norm vectors would produce NaN; treat them as maximally dissimilar.
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(norms > 0, matrix @ query_vector / norms, -1.0)

        order = np.argsort(-scores)[:top_k]
        return [
            VectorMatch(
                chunk_id=candidate_ids[index],
                score=float(scores[index]),
                metadata=payloads[candidate_ids[index]],
            )
            for index in order
        ]

    async def delete_document(self, document_id: str, *, namespace: str) -> int:
        with self._lock:
            self._load(namespace)
            metadata = self._metadata.get(namespace, {})
            doomed = [
                chunk_id
                for chunk_id, payload in metadata.items()
                if payload.get("document_id") == document_id
            ]
            for chunk_id in doomed:
                self._vectors[namespace].pop(chunk_id, None)
                metadata.pop(chunk_id, None)
            if doomed:
                self._persist(namespace)
        return len(doomed)

    async def count(self, *, namespace: str) -> int:
        with self._lock:
            self._load(namespace)
            return len(self._vectors.get(namespace, {}))

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------- pinecone store


class PineconeStore:
    """Pinecone-backed store. The SDK is synchronous, so calls run in a worker thread."""

    def __init__(
        self,
        *,
        api_key: str,
        index_name: str,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        self.index_name = index_name
        self.cloud = cloud
        self.region = region
        self._api_key = api_key
        self._client: Any | None = None
        self._index: Any | None = None

    def _connect(self) -> Any:
        if self._client is None:
            from pinecone import Pinecone

            self._client = Pinecone(api_key=self._api_key)
        return self._client

    async def ensure_ready(self, dimension: int) -> None:
        def _create() -> None:
            from pinecone import ServerlessSpec

            client = self._connect()
            existing = {index["name"] for index in client.list_indexes()}
            if self.index_name not in existing:
                logger.info(
                    "pinecone_create_index",
                    index=self.index_name,
                    dimension=dimension,
                    cloud=self.cloud,
                    region=self.region,
                )
                client.create_index(
                    name=self.index_name,
                    dimension=dimension,
                    metric="cosine",
                    spec=ServerlessSpec(cloud=self.cloud, region=self.region),
                )
            self._index = client.Index(self.index_name)

        await asyncio.to_thread(_create)

    def _require_index(self) -> Any:
        if self._index is None:
            self._index = self._connect().Index(self.index_name)
        return self._index

    @resilient()
    async def upsert(self, records: Sequence[VectorRecord], *, namespace: str) -> int:
        if not records:
            return 0

        def _upsert() -> int:
            index = self._require_index()
            payload = [
                {"id": record.chunk_id, "values": record.values, "metadata": record.metadata}
                for record in records
            ]
            # Pinecone caps request size; 100 vectors per call is the documented batch.
            for start in range(0, len(payload), 100):
                index.upsert(vectors=payload[start : start + 100], namespace=namespace)
            return len(payload)

        try:
            return await asyncio.to_thread(_upsert)
        except Exception as error:
            raise TransientProviderError(f"pinecone upsert failed: {error}") from error

    @resilient()
    async def query(
        self,
        vector: Sequence[float],
        *,
        namespace: str,
        top_k: int = 30,
        metadata_filter: Filter | None = None,
    ) -> list[VectorMatch]:
        def _query() -> list[VectorMatch]:
            index = self._require_index()
            response = index.query(
                vector=list(vector),
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
                filter=dict(metadata_filter) if metadata_filter else None,
            )
            matches: Iterable[Any] = response.get("matches", []) or []
            return [
                VectorMatch(
                    chunk_id=str(match["id"]),
                    score=float(match["score"]),
                    metadata=dict(match.get("metadata") or {}),
                )
                for match in matches
            ]

        try:
            return await asyncio.to_thread(_query)
        except Exception as error:
            raise TransientProviderError(f"pinecone query failed: {error}") from error

    async def delete_document(self, document_id: str, *, namespace: str) -> int:
        def _delete() -> int:
            index = self._require_index()
            index.delete(filter={"document_id": document_id}, namespace=namespace)
            return -1  # Pinecone does not report a deleted count.

        return await asyncio.to_thread(_delete)

    async def count(self, *, namespace: str) -> int:
        def _count() -> int:
            index = self._require_index()
            stats = index.describe_index_stats()
            namespaces = stats.get("namespaces", {}) or {}
            return int(namespaces.get(namespace, {}).get("vector_count", 0))

        return await asyncio.to_thread(_count)

    async def close(self) -> None:
        self._index = None
        self._client = None


def build_vector_store(settings: Settings) -> VectorStore:
    """Select the adapter named by `EVIDENTIA_VECTOR_BACKEND`."""
    if settings.vector_backend == "pinecone":
        if settings.pinecone_api_key is None:
            raise ValueError("PINECONE_API_KEY is required for the pinecone backend")
        return PineconeStore(
            api_key=settings.pinecone_api_key.get_secret_value(),
            index_name=settings.pinecone_index,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        )
    return LocalStore(path=settings.data_dir / "vectors")
