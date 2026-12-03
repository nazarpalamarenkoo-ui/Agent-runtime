from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import Field

from agent_runtime.common.ids import CallId
from agent_runtime.contracts.agent import OperationName
from agent_runtime.contracts.base import JsonData, SpecId, StrictModel
from agent_runtime.contracts.tool_calls import ToolEffect


class ToolDescriptor(StrictModel):
    tool: SpecId
    operation: OperationName
    description: str = Field(default="", max_length=1024)
    parameters_schema: Mapping[str, JsonData] = Field(default_factory=dict)
    effect: ToolEffect = ToolEffect.read

    @property
    def advertised_name(self) -> str:
        name = f"{self.tool}__{self.operation}"
        if len(name) > 64:
            raise ValueError(f"Advertised tool name '{name}' exceeds the 64-character limit")
        return name


def parse_advertised_name(name: str) -> tuple[str, str] | None:
    if "__" not in name:
        return None
    parts = name.split("__", 1)
    return parts[0], parts[1]


class ToolExecutionFailed(Exception):
    pass


class ToolExecutor(Protocol):
    async def execute(
        self,
        call_id: CallId,
        tool: str,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> Any:
        ...


class ToolRegistry(StrictModel):
    descriptors: Mapping[str, ToolDescriptor] = Field(default_factory=dict)

    def get_by_advertised_name(self, name: str) -> ToolDescriptor | None:
        parsed = parse_advertised_name(name)
        if not parsed:
            return None
        tool, operation = parsed
        key = f"{tool}.{operation}"
        return self.descriptors.get(key)