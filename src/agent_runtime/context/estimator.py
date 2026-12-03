import json
import math
from typing import Final, Protocol

from agent_runtime.llm.contracts import ChatMessage, ToolDefinition

DEFAULT_BYTES_PER_TOKEN: Final[float] = 2.5
BYTES_PER_TOKEN: Final[float] = DEFAULT_BYTES_PER_TOKEN
MESSAGE_WRAPPER_OVERHEAD: Final[int] = 4  # <|im_start|>role ... <|im_end|>
TOOL_SCHEMA_BASE_OVERHEAD: Final[int] = 200


class TokenEstimator(Protocol):
    def estimate_text(self, text: str | None) -> int:
        ...

    def estimate_message(self, message: ChatMessage) -> int:
        ...

    def estimate_tools(self, tools: tuple[ToolDefinition, ...]) -> int:
        ...


class HeuristicTokenEstimator:
    def __init__(
        self,
        bytes_per_token: float = DEFAULT_BYTES_PER_TOKEN,
        tool_overhead: int = TOOL_SCHEMA_BASE_OVERHEAD,
    ) -> None:
        self.bytes_per_token = max(1.0, float(bytes_per_token))
        self.tool_overhead = max(0, int(tool_overhead))

    def estimate_text(self, text: str | None) -> int:
        if not text:
            return 0
        raw_bytes = text.encode("utf-8")
        return max(1, math.ceil(len(raw_bytes) / self.bytes_per_token))

    def estimate_message(self, message: ChatMessage) -> int:
        tokens = MESSAGE_WRAPPER_OVERHEAD
        if message.content:
            tokens += self.estimate_text(message.content)
        if message.name:
            tokens += self.estimate_text(message.name) + 1
        if message.tool_call_id:
            tokens += self.estimate_text(message.tool_call_id) + 1

        for tc in message.tool_calls:
            tokens += 4
            tokens += self.estimate_text(tc.function.name)
            args_str = json.dumps(tc.function.arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            tokens += self.estimate_text(args_str)

        return tokens

    def estimate_tools(self, tools: tuple[ToolDefinition, ...]) -> int:
        if not tools:
            return 0
        total = self.tool_overhead
        for tool in tools:
            canonical_tool = {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            raw_json = json.dumps(canonical_tool, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            total += self.estimate_text(raw_json) + 4
        return total