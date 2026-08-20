"""Circuit breaker (design doc §36).

§36 requires timeout, retry, exponential backoff, jitter **and** a circuit breaker on
every external call. Retry alone is not enough: when a dependency is durably unavailable
— an expired key, an exhausted credit balance, a dead region — every call still pays a
full network round-trip before failing over to the fallback path. Over a 300-query
evaluation that turns a 30-second run into a 24-minute one.

The breaker makes a durable failure cheap: after `failure_threshold` consecutive
failures it opens, callers skip the dependency entirely, and it half-opens after
`reset_after_seconds` to check whether the dependency came back.
"""

from __future__ import annotations

import time
from typing import Literal

from evidentia.observability.logging import get_logger

logger = get_logger(__name__)

State = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Trips after repeated failures; recovers after a cooldown."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        reset_after_seconds: float = 60.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_after_seconds = reset_after_seconds
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> State:
        if self._opened_at is None:
            return "closed"
        if time.monotonic() - self._opened_at >= self.reset_after_seconds:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        """True when the dependency should be called."""
        return self.state != "open"

    def record_success(self) -> None:
        if self._opened_at is not None:
            logger.info("circuit_closed", circuit=self.name)
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold and self._opened_at is None:
            self._opened_at = time.monotonic()
            logger.warning(
                "circuit_opened",
                circuit=self.name,
                consecutive_failures=self._consecutive_failures,
                reset_after_seconds=self.reset_after_seconds,
            )

    def reset(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None
