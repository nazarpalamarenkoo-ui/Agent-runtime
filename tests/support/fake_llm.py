import asyncio
import json
from collections.abc import Callable, Sequence, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.validation.schema_resolver import SchemaNotFound


class FakeClock:
    """Canonical FakeClock for deterministic time advancement in tests."""

    def __init__(self, initial_time: datetime | None = None) -> None:
        self._now = initial_time or datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


class FakeSleeper:
    def __init__(self, clock: FakeClock | None = None) -> None:
        self.sleep_calls: list[float] = []
        self.clock = clock

    async def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        if self.clock is not None:
            self.clock.advance(seconds)


class FakeLLMAdapter:
    def __init__(
        self,
        responses: Sequence[str | dict[str, Any] | Exception] | None = None,
        *,
        default_model: str = "test-model",
    ) -> None:
        self.responses: list[str | dict[str, Any] | Exception] = list(responses or [])
        self.calls: list[LLMRequest] = []
        self.default_model = default_model
        self.hang = False
        self.before_generate_hook: Callable[[LLMRequest], None] | None = None
        self._hang_event = asyncio.Event()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self.before_generate_hook:
            self.before_generate_hook(request)

        if self.hang:
            await self._hang_event.wait()

        if not self.responses:
            return LLMResponse(
                content=json.dumps({"result": "default"}),
                model=self.default_model,
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            )

        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        elif isinstance(resp, dict):
            content = json.dumps(resp)
        else:
            content = str(resp)

        return LLMResponse(
            content=content,
            model=request.model or self.default_model,
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )


class DictSchemaResolver:
    def __init__(self, schemas: Mapping[str, Mapping[str, Any]]) -> None:
        self.schemas = dict(schemas)

    def resolve(self, ref: SchemaRef) -> Mapping[str, Any]:
        if ref.ref in self.schemas:
            return self.schemas[ref.ref]
        raise SchemaNotFound(f"Schema '{ref.ref}' not found in DictSchemaResolver")