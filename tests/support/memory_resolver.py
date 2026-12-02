from collections.abc import Mapping
from typing import Any

from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.validation.schema_resolver import SchemaNotFound, check_json_schema


class InMemorySchemaResolver:

    def __init__(self, schemas: Mapping[str, Any]) -> None:
        self._schemas = dict(schemas)

    def resolve(self, ref: SchemaRef) -> Mapping[str, Any]:
        if ref.ref not in self._schemas:
            raise SchemaNotFound(ref.ref)
        return check_json_schema(self._schemas[ref.ref], origin=ref.ref)
