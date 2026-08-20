"""Shared reliability wrapper for every outbound provider call (design doc §36).

Timeout + retry + exponential backoff + jitter. Import `resilient` rather than
hand-rolling `tenacity` decorators at call sites, so the policy stays in one place.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any, ParamSpec, TypeVar

import structlog
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from evidentia.config import get_settings

P = ParamSpec("P")
T = TypeVar("T")

logger = structlog.get_logger(__name__)


class TransientProviderError(Exception):
    """Raised by adapters for failures that are worth retrying."""


#: Exceptions that always warrant a retry, regardless of provider.
RETRYABLE: tuple[type[BaseException], ...] = (
    TransientProviderError,
    TimeoutError,
    ConnectionError,
)


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    logger.warning(
        "provider_call_retry",
        attempt=state.attempt_number,
        seconds_since_start=round(state.seconds_since_start or 0.0, 3),
        error=repr(exc) if exc else None,
    )


def resilient(
    *extra_retryable: type[BaseException],
) -> Callable[[Callable[P, Coroutine[Any, Any, T]]], Callable[P, Coroutine[Any, Any, T]]]:
    """Decorate an async provider call with the project-wide retry policy.

    Usage::

        @resilient(anthropic.APIConnectionError, anthropic.RateLimitError)
        async def _create(...) -> Message: ...

    Provider-specific retryable exception types are passed in by the adapter so this
    module keeps no provider imports (see the provider boundary in CLAUDE.md).
    """
    retryable = RETRYABLE + tuple(extra_retryable)

    def decorator(
        fn: Callable[P, Coroutine[Any, Any, T]],
    ) -> Callable[P, Coroutine[Any, Any, T]]:
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            settings = get_settings()
            retrying = AsyncRetrying(
                stop=stop_after_attempt(settings.retry_attempts),
                wait=wait_exponential_jitter(
                    initial=settings.retry_min_seconds,
                    max=settings.retry_max_seconds,
                    jitter=settings.retry_min_seconds,
                ),
                retry=retry_if_exception_type(retryable),
                before_sleep=_log_retry,
                reraise=True,
            )
            async for attempt in retrying:
                with attempt:
                    return await fn(*args, **kwargs)
            raise AssertionError("unreachable: AsyncRetrying always yields or raises")

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        wrapper.__qualname__ = fn.__qualname__
        return wrapper

    return decorator
