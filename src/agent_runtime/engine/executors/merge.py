from collections.abc import Mapping
from typing import Any

from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import MergeNode, MergeStrategy, ParallelNode
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.engine.reducers import BUILTIN_REDUCERS
from agent_runtime.validation.schema_resolver import SchemaResolver


class ParallelNodeExecutor:
    """Forwards input data transparently to all parallel branch nodes."""

    def __init__(self, node_spec: ParallelNode) -> None:
        self.node_spec = node_spec

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        return input_data if input_data is not None else {}


class MergeNodeExecutor:
    """Merges parallel branch outputs using all, first_success, or reducer strategy."""

    def __init__(
        self,
        node_spec: MergeNode,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        branch_outputs: dict[str, Any] = (
            dict(input_data) if isinstance(input_data, Mapping) else {"value": input_data}
        )

        match self.node_spec.strategy:
            case MergeStrategy.all:
                result: Any = branch_outputs

            case MergeStrategy.first_success:
                if len(branch_outputs) == 1:
                    result = next(iter(branch_outputs.values()))
                else:
                    result = branch_outputs

            case MergeStrategy.reducer:
                reducer_name = self.node_spec.reducer or ""
                reducer_fn = BUILTIN_REDUCERS.get(reducer_name)
                if reducer_fn is None:
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.internal_error,
                            message=(
                                f"Unknown merge reducer '{reducer_name}' in node '{key.node_id}'. "
                                f"Available reducers: {sorted(BUILTIN_REDUCERS.keys())}"
                            ),
                        )
                    )
                result = reducer_fn(branch_outputs)

        if isinstance(result, dict):
            inject_meta = self.node_spec.output_schema is None
            if not inject_meta and self.schema_resolver is not None and self.node_spec.output_schema is not None:
                try:
                    resolved = self.schema_resolver.resolve(self.node_spec.output_schema)
                    props = resolved.get("properties") if isinstance(resolved, dict) else None
                    if isinstance(props, dict) and ("status" in props or "summary" in props):
                        inject_meta = True
                except Exception:
                    pass
            if inject_meta:
                result.setdefault("status", "completed")
                result.setdefault("summary", f"Merged branches: {', '.join(branch_outputs.keys())}")

        validate_against_schema(
            data=result,
            schema_ref=self.node_spec.output_schema,
            resolver=self.schema_resolver,
            node_id=key.node_id,
        )
        return result