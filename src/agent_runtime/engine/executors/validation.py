from typing import Any

import jsonschema

from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.validation.schema_resolver import (
    SchemaInvalid,
    SchemaNotFound,
    SchemaResolver,
)


def validate_against_schema(
    data: Any,
    schema_ref: SchemaRef | None,
    resolver: SchemaResolver | None,
    node_id: str,
) -> None:
    if schema_ref is None or resolver is None:
        return

    try:
        schema = resolver.resolve(schema_ref)
    except SchemaNotFound as err:
        raise NodeExecutionError(
            StructuredError.create(
                code=ErrorCode.internal_error,
                message=f"Schema not found for node '{node_id}': {err}",
            )
        ) from err
    except SchemaInvalid as err:
        raise NodeExecutionError(
            StructuredError.create(
                code=ErrorCode.internal_error,
                message=f"Schema is invalid for node '{node_id}': {err}",
            )
        ) from err

    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError as err:
        raise NodeExecutionError(
            StructuredError.create(
                code=ErrorCode.output_schema_violation,
                message=f"Output schema violation in node '{node_id}': {err.message}",
            )
        ) from err