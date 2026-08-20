"""Raw source storage (design doc §2).

S3/MinIO in the deferred Phase 5; a content-addressed local directory here. Blobs are
keyed by SHA256 so re-uploading identical bytes is naturally deduplicated, matching the
§34 idempotency model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class BlobStore(Protocol):
    def put(self, data: bytes, *, content_hash: str, suffix: str = "") -> str: ...

    def get(self, uri: str) -> bytes: ...

    def exists(self, uri: str) -> bool: ...

    def delete(self, uri: str) -> bool: ...


class LocalBlobStore:
    """Content-addressed files under `<data_dir>/blobs/<aa>/<hash><suffix>`."""

    scheme = "file://"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path_for(self, content_hash: str, suffix: str) -> Path:
        return self.root / content_hash[:2] / f"{content_hash}{suffix}"

    def put(self, data: bytes, *, content_hash: str, suffix: str = "") -> str:
        target = self._path_for(content_hash, suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(data)
        return f"{self.scheme}{target}"

    def _resolve(self, uri: str) -> Path:
        return Path(uri.removeprefix(self.scheme))

    def get(self, uri: str) -> bytes:
        return self._resolve(uri).read_bytes()

    def exists(self, uri: str) -> bool:
        return self._resolve(uri).exists()

    def delete(self, uri: str) -> bool:
        path = self._resolve(uri)
        if path.exists():
            path.unlink()
            return True
        return False
