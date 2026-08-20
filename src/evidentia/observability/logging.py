"""Structured logging with run/trace correlation (design doc §41).

Every research run gets a `run_id` and a `trace_id`; binding them here means every log
line emitted anywhere downstream carries them without being threaded through call
signatures.
"""

from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import structlog

_configured = False


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    """Configure structlog + stdlib logging. Idempotent."""
    global _configured
    if _configured:
        return

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:16]}"


def new_trace_id() -> str:
    return uuid.uuid4().hex


@contextmanager
def bind_run(run_id: str | None = None, trace_id: str | None = None, **extra: Any) -> Iterator[str]:
    """Bind run/trace identifiers for the duration of the block.

    Yields the run_id so callers can persist it alongside the research run.
    """
    resolved_run_id = run_id or new_run_id()
    tokens = structlog.contextvars.bind_contextvars(
        run_id=resolved_run_id,
        trace_id=trace_id or new_trace_id(),
        **extra,
    )
    try:
        yield resolved_run_id
    finally:
        structlog.contextvars.reset_contextvars(**tokens)


def reset_logging_for_tests() -> None:
    """Allow tests to reconfigure logging."""
    global _configured
    _configured = False
    structlog.contextvars.clear_contextvars()
