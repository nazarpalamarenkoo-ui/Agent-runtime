from typing import Any, Protocol

from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.runtime import NodeKey


class NodeExecutionError(Exception):
    """Exception raised by node executors wrapping a StructuredError."""

    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.message)
        self.error = error


class NodeExecutor(Protocol):
    async def execute(
        self,
        key: NodeKey,
        attempt: int,
        input_data: Any,
    ) -> Any:
        ...