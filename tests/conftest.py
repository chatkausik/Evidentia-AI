"""Shared test fixtures.

Two guarantees this file enforces for the whole suite:

1. Tests never read the developer's real `.env` (``_env_file=None``).
2. Tests never make live provider calls — no API keys are set, and the vector backend
   defaults to the offline ``local`` adapter.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from evidentia.config import settings as settings_module
from evidentia.config.settings import Settings
from evidentia.observability import logging as logging_module


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Strip provider credentials so an accidental live call fails loudly."""
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "COHERE_API_KEY",
        "PINECONE_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    os.environ.setdefault("EVIDENTIA_VECTOR_BACKEND", "local")
    yield


@pytest.fixture
def make_settings(tmp_path: Path) -> Any:
    """Build an isolated Settings instance rooted in tmp_path."""

    def _factory(**overrides: Any) -> Settings:
        defaults: dict[str, Any] = {
            "vector_backend": "local",
            "embedding_backend": "hashing",
            "rerank_backend": "none",
            "embedding_dimensions": 256,
            "db_path": tmp_path / "evidentia.db",
            "data_dir": tmp_path,
            "log_json": True,
        }
        defaults.update(overrides)
        return Settings(_env_file=None, **defaults)

    return _factory


@pytest.fixture
def settings(make_settings: Any, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """An isolated Settings instance, installed as the process-wide singleton."""
    instance = make_settings()
    settings_module.get_settings.cache_clear()
    monkeypatch.setattr(settings_module, "get_settings", lambda: instance)
    for module_name in ("evidentia.observability.retry",):
        monkeypatch.setattr(f"{module_name}.get_settings", lambda: instance, raising=False)
    return instance


@pytest.fixture(autouse=True)
def _reset_logging() -> Iterator[None]:
    logging_module.reset_logging_for_tests()
    yield
    logging_module.reset_logging_for_tests()
