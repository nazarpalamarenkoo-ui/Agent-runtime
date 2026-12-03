from typing import Any

from agent_runtime.contracts.nodes import InputNode, OutputNode
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.validation.schema_resolver import SchemaResolver


class PassthroughInputExecutor:
    def __init__(
        self,
        node_spec: InputNode,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        validate_against_schema(
            data=input_data,
            schema_ref=self.node_spec.output_schema,
            resolver=self.schema_resolver,
            node_id=key.node_id,
        )
        return input_data


class PassthroughOutputExecutor:
    def __init__(
        self,
        node_spec: OutputNode,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        validate_against_schema(
            data=input_data,
            schema_ref=self.node_spec.output_schema,
            resolver=self.schema_resolver,
            node_id=key.node_id,
        )
        return input_data