"""The Claude client — the one place the `anthropic` SDK is imported.

**Provider boundary (CLAUDE.md): every LLM call in this codebase goes through here.**
OpenAI is embeddings-only and Cohere is reranking-only; neither may be used for
generation, and this module must never import them.

Opus 5 specifics enforced here (see the API notes in CLAUDE.md):

* `thinking={"type": "adaptive"}` — `budget_tokens` is rejected with a 400.
* structured output via `client.messages.parse(output_format=Model)`, never a prefill.
* usage is captured per call for the `agent_events` trail (§41).
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from evidentia.config import Settings, get_settings
from evidentia.observability import TransientProviderError, get_logger, resilient

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

#: Claude API pricing per million tokens, for the cost column in §41 / §24.
_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


class LLMUsage(BaseModel):
    """Per-call accounting, persisted to `agent_events`."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def cost_usd(self) -> float:
        input_rate, output_rate = _PRICING_PER_MTOK.get(self.model, (0.0, 0.0))
        return (self.input_tokens * input_rate + self.output_tokens * output_rate) / 1_000_000


#: Called after every LLM request so callers can persist an `agent_events` row.
UsageSink = Callable[[str, LLMUsage], Awaitable[None] | None]


@runtime_checkable
class StructuredLLM(Protocol):
    """The seam agents depend on, so tests can substitute a scripted model."""

    @property
    def model(self) -> str: ...

    async def parse(
        self,
        schema: type[T],
        *,
        prompt: str,
        system: str | None = None,
        node: str = "llm",
        max_tokens: int | None = None,
    ) -> T: ...


class ClaudeClient:
    """Async Anthropic client returning validated Pydantic objects."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-opus-5",
        max_tokens: int = 16_000,
        timeout: float = 60.0,
        usage_sink: UsageSink | None = None,
    ) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout)
        self._model = model
        self._max_tokens = max_tokens
        self._usage_sink = usage_sink

    @property
    def model(self) -> str:
        return self._model

    async def _record(self, node: str, usage: LLMUsage) -> None:
        logger.info(
            "llm_call",
            node=node,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            latency_ms=round(usage.latency_ms, 1),
            cost_usd=round(usage.cost_usd, 6),
        )
        if self._usage_sink is None:
            return
        result = self._usage_sink(node, usage)
        if isinstance(result, Awaitable):
            await result

    @resilient()
    async def _parse_once(
        self,
        schema: type[T],
        *,
        prompt: str,
        system: str | None,
        max_tokens: int,
    ) -> tuple[T, LLMUsage]:
        from anthropic import APIConnectionError, APIStatusError, RateLimitError

        started = time.perf_counter()
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            # Adaptive thinking: `budget_tokens` is a 400 on Opus 5.
            "thinking": {"type": "adaptive"},
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
        }
        if system is not None:
            request["system"] = system

        try:
            response = await self._client.messages.parse(**request)
        except (RateLimitError, APIConnectionError) as error:
            raise TransientProviderError(f"anthropic unavailable: {error}") from error
        except APIStatusError as error:
            if error.status_code >= 500:
                raise TransientProviderError(f"anthropic 5xx: {error}") from error
            raise

        # Safety classifiers can decline with HTTP 200; check before reading content.
        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMRefusalError(
                f"Claude declined this request (category: {getattr(details, 'category', None)})"
            )

        parsed = response.parsed_output
        if parsed is None:
            raise LLMOutputError(f"Claude returned no parsable {schema.__name__}")

        raw_usage = getattr(response, "usage", None)
        usage = LLMUsage(
            model=self._model,
            input_tokens=getattr(raw_usage, "input_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(raw_usage, "cache_read_input_tokens", 0) or 0,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return parsed, usage

    async def parse(
        self,
        schema: type[T],
        *,
        prompt: str,
        system: str | None = None,
        node: str = "llm",
        max_tokens: int | None = None,
    ) -> T:
        parsed, usage = await self._parse_once(
            schema,
            prompt=prompt,
            system=system,
            max_tokens=max_tokens or self._max_tokens,
        )
        await self._record(node, usage)
        return parsed

    async def close(self) -> None:
        await self._client.close()


class LLMRefusalError(RuntimeError):
    """Claude declined the request (`stop_reason == "refusal"`)."""


class LLMOutputError(RuntimeError):
    """Claude returned a response with no valid structured payload."""


class ScriptedLLM:
    """Test double: returns queued responses in order.

    Keeps the suite free of live calls while still exercising every agent code path.
    """

    def __init__(
        self, responses: Sequence[BaseModel] | None = None, model: str = "scripted"
    ) -> None:
        self._responses: list[BaseModel] = list(responses or [])
        self._model = model
        self.calls: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return self._model

    def queue(self, *responses: BaseModel) -> None:
        self._responses.extend(responses)

    async def parse(
        self,
        schema: type[T],
        *,
        prompt: str,
        system: str | None = None,
        node: str = "llm",
        max_tokens: int | None = None,
    ) -> T:
        self.calls.append({"schema": schema, "prompt": prompt, "system": system, "node": node})
        if not self._responses:
            raise AssertionError(
                f"ScriptedLLM exhausted: nothing queued for {schema.__name__} at node '{node}'"
            )
        response = self._responses.pop(0)
        if not isinstance(response, schema):
            raise AssertionError(
                f"ScriptedLLM queued {type(response).__name__} but node '{node}' "
                f"requested {schema.__name__}"
            )
        return response


def build_llm(
    settings: Settings | None = None, *, usage_sink: UsageSink | None = None
) -> StructuredLLM:
    config = settings or get_settings()
    if config.anthropic_api_key is None:
        raise ValueError("ANTHROPIC_API_KEY is required for LLM-backed features")
    return ClaudeClient(
        api_key=config.anthropic_api_key.get_secret_value(),
        model=config.llm_model,
        max_tokens=config.llm_max_tokens,
        timeout=config.request_timeout_seconds,
        usage_sink=usage_sink,
    )
