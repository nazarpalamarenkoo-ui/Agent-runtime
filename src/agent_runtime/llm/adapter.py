from typing import Protocol

from agent_runtime.llm.contracts import LLMRequest, LLMResponse


class LLMAdapter(Protocol):

    async def generate(self, request: LLMRequest) -> LLMResponse:
        ...