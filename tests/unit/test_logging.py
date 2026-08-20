from __future__ import annotations

import json

import structlog

from evidentia.observability import bind_run, configure_logging, get_logger


def test_bind_run_attaches_correlation_ids(capsys: object) -> None:
    configure_logging(level="INFO", json_output=True)
    logger = get_logger("test")

    with bind_run(run_id="run_fixed", trace_id="trace_fixed") as run_id:
        assert run_id == "run_fixed"
        logger.info("inside")

    captured = capsys.readouterr().out.strip()  # type: ignore[attr-defined]
    record = json.loads(captured.splitlines()[-1])
    assert record["run_id"] == "run_fixed"
    assert record["trace_id"] == "trace_fixed"
    assert record["event"] == "inside"


def test_context_is_cleared_on_exit() -> None:
    configure_logging(level="INFO", json_output=True)
    with bind_run(run_id="run_a"):
        pass
    assert "run_id" not in structlog.contextvars.get_contextvars()


def test_generated_ids_are_unique() -> None:
    with bind_run() as first, bind_run() as second:
        assert first != second
        assert first.startswith("run_")
