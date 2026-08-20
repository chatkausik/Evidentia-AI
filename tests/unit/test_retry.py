from __future__ import annotations

from typing import Any

import pytest

from evidentia.observability.retry import TransientProviderError, resilient


async def test_succeeds_without_retrying(settings: Any) -> None:
    calls = 0

    @resilient()
    async def op() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    assert await op() == "ok"
    assert calls == 1


async def test_retries_transient_failures_then_succeeds(settings: Any) -> None:
    calls = 0

    @resilient()
    async def op() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TransientProviderError("boom")
        return "ok"

    assert await op() == "ok"
    assert calls == 3


async def test_gives_up_after_the_configured_attempts(settings: Any) -> None:
    calls = 0

    @resilient()
    async def op() -> str:
        nonlocal calls
        calls += 1
        raise TransientProviderError("always down")

    with pytest.raises(TransientProviderError):
        await op()
    assert calls == settings.retry_attempts


async def test_does_not_retry_unexpected_exceptions(settings: Any) -> None:
    calls = 0

    @resilient()
    async def op() -> str:
        nonlocal calls
        calls += 1
        raise ValueError("programming error")

    with pytest.raises(ValueError):
        await op()
    assert calls == 1


async def test_provider_specific_exceptions_are_retryable(settings: Any) -> None:
    class FakeRateLimit(Exception):
        pass

    calls = 0

    @resilient(FakeRateLimit)
    async def op() -> str:
        nonlocal calls
        calls += 1
        if calls < 2:
            raise FakeRateLimit
        return "ok"

    assert await op() == "ok"
    assert calls == 2


async def test_decorator_preserves_identity(settings: Any) -> None:
    @resilient()
    async def named_operation() -> None:
        """Docstring survives."""

    assert named_operation.__name__ == "named_operation"
    assert named_operation.__doc__ == "Docstring survives."
