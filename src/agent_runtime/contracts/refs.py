from enum import StrEnum
from typing import Annotated, Any, Self, assert_never

from pydantic import (
    BeforeValidator,
    Field,
    PlainSerializer,
    StringConstraints,
    WithJsonSchema,
    model_validator,
)

from agent_runtime.contracts.base import SpecId, StrictModel

MAX_REF_LENGTH: int = 256
MAX_PATH_DEPTH: int = 16

PathSegment = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$",
        min_length=1,
        max_length=64,
    ),
]

ArtifactIdText = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$",
        min_length=1,
        max_length=64,
    ),
]


class RefParseError(ValueError):
    """Error raised when parsing an invalid data source reference string."""


class SourceKind(StrEnum):
    run_input = "run_input"
    node_output = "node_output"
    artifact = "artifact"


class SourceRef(StrictModel):
    
    kind: SourceKind
    node_id: SpecId | None = None
    artifact_id: ArtifactIdText | None = None
    path: tuple[PathSegment, ...] = Field(default=(), max_length=MAX_PATH_DEPTH)

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        match self.kind:
            case SourceKind.node_output:
                if self.node_id is None:
                    raise ValueError("node_output requires node_id")
                if self.artifact_id is not None:
                    raise ValueError("node_output cannot have artifact_id")

            case SourceKind.artifact:
                if self.artifact_id is None:
                    raise ValueError("artifact requires artifact_id")
                if self.node_id is not None:
                    raise ValueError("artifact cannot have node_id")
                if len(self.path) > 0:
                    raise ValueError("artifact reference cannot contain nested path")

            case SourceKind.run_input:
                if self.node_id is not None:
                    raise ValueError("run_input cannot have node_id")
                if self.artifact_id is not None:
                    raise ValueError("run_input cannot have artifact_id")

        return self


def parse_source_ref(raw: str) -> SourceRef:
    if not isinstance(raw, str):
        raise RefParseError(f"Expected string reference, got {type(raw).__name__}")

    if not raw:
        raise RefParseError("Reference string cannot be empty")

    if len(raw) > MAX_REF_LENGTH:
        raise RefParseError(f"Reference '{raw[:30]}...' exceeds maximum length of {MAX_REF_LENGTH} chars")

    if any(c.isspace() for c in raw):
        raise RefParseError(f"Whitespaces are forbidden inside reference: '{raw}'")

    if raw.startswith("artifact:"):
        artifact_id = raw[len("artifact:") :]
        if not artifact_id:
            raise RefParseError(f"Missing artifact ID in '{raw}'; expected 'artifact:<id>'")
        try:
            return SourceRef(kind=SourceKind.artifact, artifact_id=artifact_id)
        except ValueError as err:
            raise RefParseError(f"Invalid artifact reference '{raw}': {err}") from err

    segments = raw.split(".")

    if any(segment == "" for segment in segments):
        raise RefParseError(f"Empty segments are forbidden in reference: '{raw}'")

    first = segments[0]

    match first:
        case "run":
            if len(segments) < 2 or segments[1] != "input":
                raise RefParseError(f"Unknown source path in '{raw}'; expected 'run.input' or 'run.input.<path>'")
            path = tuple(segments[2:])
            kind = SourceKind.run_input
            node_id = None

        case "nodes":
            if len(segments) < 3 or segments[2] != "output":
                raise RefParseError(
                    f"Unknown source path in '{raw}'; expected 'nodes.<node_id>.output' or 'nodes.<node_id>.output.<path>'"
                )
            node_id = segments[1]
            path = tuple(segments[3:])
            kind = SourceKind.node_output

        case _:
            raise RefParseError(
                f"Unknown source kind in '{raw}'; expected 'run.input...', 'nodes.<id>.output...', or 'artifact:<id>'"
            )

    try:
        return SourceRef(
            kind=kind,
            node_id=node_id,
            path=path,
        )
    except ValueError as err:
        raise RefParseError(f"Failed to parse reference '{raw}': {err}") from err


def format_source_ref(ref: SourceRef) -> str:
    
    match ref.kind:
        case SourceKind.artifact:
            return f"artifact:{ref.artifact_id}"

        case SourceKind.run_input:
            base = "run.input"
            return f"{base}.{'.'.join(ref.path)}" if ref.path else base

        case SourceKind.node_output:
            base = f"nodes.{ref.node_id}.output"
            return f"{base}.{'.'.join(ref.path)}" if ref.path else base

        case _ as unreachable:
            assert_never(unreachable)


def _validate_source_ref_field(value: Any) -> Any:
    if isinstance(value, str):
        return parse_source_ref(value)
    return value


SourceRefField = Annotated[
    SourceRef,
    BeforeValidator(_validate_source_ref_field),
    PlainSerializer(format_source_ref, return_type=str, when_used="always"),
    WithJsonSchema(
        {
            "type": "string",
            "description": "Data reference string (e.g., 'run.input.field', 'nodes.task.output.res', 'artifact:art_1')",
        }
    ),
]