from collections.abc import Mapping
from typing import Any, Final, Literal

from pydantic import Field

from agent_runtime.contracts.base import (
    JsonData,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
)
from agent_runtime.contracts.errors import ErrorCode

DEFAULT_LLM_TIMEOUT: Final[float] = 60.0

ChatRole = Literal["system", "user", "assistant", "tool"]


class ToolCallFunction(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    arguments: Mapping[str, JsonData] = Field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None


class ToolCallMessage(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    type: Literal["function"] = "function"
    function: ToolCallFunction
    thought_signature: str | None = None


class ToolDefinition(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=1024)
    parameters: Mapping[str, JsonData] = Field(default_factory=dict)


class ChatMessage(StrictModel):
    role: ChatRole
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCallMessage, ...] = Field(default=())


class LLMRequest(StrictModel):
    model: str = Field(min_length=1, max_length=200)
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = Field(default=())
    temperature: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: StrictInt | None = Field(default=None, ge=1)
    metadata: Mapping[str, JsonData] = Field(default_factory=dict)

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        *,
        model: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: Mapping[str, JsonData] | None = None,
    ) -> "LLMRequest":
        msgs = []
        if system_prompt:
            msgs.append(ChatMessage(role="system", content=system_prompt))
        msgs.append(ChatMessage(role="user", content=prompt))
        return cls(
            model=model,
            messages=tuple(msgs),
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata or {},
        )

    @property
    def prompt(self) -> str:
        for msg in reversed(self.messages):
            if msg.role == "user" and msg.content:
                return msg.content
        return ""

    @property
    def system_prompt(self) -> str | None:
        for msg in self.messages:
            if msg.role == "system":
                return msg.content
        return None


class LLMResponse(StrictModel):
    content: str | None = None
    tool_calls: tuple[ToolCallMessage, ...] = Field(default=())
    model: str
    usage: Mapping[str, StrictInt] = Field(default_factory=dict)
    finish_reason: str | None = None


class LLMCapabilities(StrictModel):
    streaming: bool = False
    structured_output: bool = True
    tool_calling: bool = True


class LLMError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        retry_after: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.details = dict(details or {})
