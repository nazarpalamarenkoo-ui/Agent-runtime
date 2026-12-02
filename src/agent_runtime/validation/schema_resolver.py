from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Protocol

from jsonschema.exceptions import SchemaError  # type: ignore[import-untyped]
from jsonschema.validators import validator_for  # type: ignore[import-untyped]

from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.validation.json_io import FileMissing, FileReadError, loads_strict, read_text_limited

DEFAULT_MAX_SCHEMA_BYTES: Final[int] = 1024 * 1024


class SchemaNotFound(Exception):
    pass


class SchemaInvalid(Exception):
    pass


class SchemaResolver(Protocol):
    def resolve(self, ref: SchemaRef) -> Mapping[str, Any]:
        ...

    
def check_json_schema(schema: Any, *, origin: str) -> Mapping[str, Any]:
    if not isinstance(schema, dict):
        raise SchemaInvalid(f"{origin}: schema root must be a JSON object")
    try:
        validator_for(schema).check_schema(schema)
    except SchemaError as err:
        raise SchemaInvalid(f"{origin}: not a valid JSON Schema: {err.message}") from err
    return schema


class FileSchemaResolver:
    def __init__(self, base_dir: Path | str, *, max_bytes: int = DEFAULT_MAX_SCHEMA_BYTES) -> None:
        self._base_dir = Path(base_dir).resolve()
        self._max_bytes = max_bytes
        self._cache: dict[str, Mapping[str, Any]] = {}

    def resolve(self, ref: SchemaRef) -> Mapping[str, Any]:
        cached = self._cache.get(ref.ref)
        if cached is not None:
            return cached
        schema = self._load(ref.ref)
        self._cache[ref.ref] = schema
        return schema

    def _load(self, ref_text: str) -> Mapping[str, Any]:
        candidate = (self._base_dir / ref_text).resolve()
        if not candidate.is_relative_to(self._base_dir):
            raise SchemaInvalid(f"{ref_text}: path escapes the schema directory")
        try:
            text = read_text_limited(candidate, self._max_bytes)
        except FileMissing as err:
            raise SchemaNotFound(f"{ref_text}: file not found") from err
        except FileReadError as err:
            raise SchemaInvalid(f"{ref_text}: {err}") from err
        try:
            value, duplicates = loads_strict(text)
        except (ValueError, RecursionError) as err:
            raise SchemaInvalid(f"{ref_text}: invalid JSON: {err}") from err
        if duplicates:
            raise SchemaInvalid(f"{ref_text}: duplicate JSON keys: {', '.join(duplicates)}")
        return check_json_schema(value, origin=ref_text)


class LookupStatus(StrEnum):
    found = "found"
    missing = "missing"
    unknown = "unknown"


class MissingReason(StrEnum):
    closed_schema = "closed_schema"
    open_schema = "open_schema"
    not_an_object = "not_an_object"


@dataclass(frozen=True)
class PathLookup:
    status: LookupStatus
    reason: MissingReason | None = None
    at: int = 0

    @property
    def closed(self) -> bool:
        return self.reason in (MissingReason.closed_schema, MissingReason.not_an_object)


FOUND: Final = PathLookup(LookupStatus.found)
UNKNOWN: Final = PathLookup(LookupStatus.unknown)


def _missing(reason: MissingReason, at: int) -> PathLookup:
    return PathLookup(LookupStatus.missing, reason=reason, at=at)


_OPAQUE_KEYWORDS: Final = (
    "$ref", "$dynamicRef", "oneOf", "anyOf", "allOf", "not", "if", "then", "else", "dependentSchemas",
)


def lookup_path(schema: Any, path: Sequence[str]) -> PathLookup:
    node = schema
    for position, segment in enumerate(path):
        if not isinstance(node, Mapping):
            return UNKNOWN
        if any(keyword in node for keyword in _OPAQUE_KEYWORDS):
            return UNKNOWN

        declared = node.get("type")
        types = [declared] if isinstance(declared, str) else list(declared or [])
        if "array" in types:
            return UNKNOWN
        if types and "object" not in types:
            return _missing(MissingReason.not_an_object, position)

        properties = node.get("properties")
        if isinstance(properties, Mapping) and segment in properties:
            node = properties[segment]
            continue
        if "patternProperties" in node:
            return UNKNOWN

        additional = node.get("additionalProperties")
        if additional is False:
            return _missing(MissingReason.closed_schema, position)
        if isinstance(additional, Mapping):
            node = additional
            continue
        return _missing(MissingReason.open_schema, position)
    return FOUND

class SnapshotSchemaResolver:

    def __init__(
        self,
        schemas: Mapping[str, Mapping[str, Any]],
        fallback: SchemaResolver | None = None,
    ) -> None:
        self._schemas: dict[str, Mapping[str, Any]] = {
            k: check_json_schema(dict(v), origin=k) for k, v in schemas.items()
        }
        self._fallback = fallback

    def resolve(self, ref: SchemaRef) -> Mapping[str, Any]:
        if ref.ref in self._schemas:
            return self._schemas[ref.ref]
        if self._fallback is not None:
            resolved = self._fallback.resolve(ref)
            self._schemas[ref.ref] = resolved
            return resolved
        raise SchemaNotFound(f"{ref.ref}: schema not found in run snapshot")
    
def extract_pipeline_schemas(
    nodes: Sequence[Any],
    resolver: SchemaResolver | None,
) -> dict[str, Mapping[str, Any]]:
    """Collects all node output_schema definitions into a dict for spec_snapshots."""
    if resolver is None:
        return {}
    collected: dict[str, Mapping[str, Any]] = {}
    for node in nodes:
        schema_ref = getattr(node, "output_schema", None)
        if isinstance(schema_ref, SchemaRef) and schema_ref.ref not in collected:
            collected[schema_ref.ref] = resolver.resolve(schema_ref)
    return collected