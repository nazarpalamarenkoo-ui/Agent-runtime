from collections.abc import Mapping
from typing import Any

from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.refs import SourceKind, SourceRef, parse_source_ref


class ResolutionError(Exception):
    """Raised when a data reference cannot be resolved against available runtime data."""


def resolve_source_ref(
    ref: SourceRef | str,
    *,
    run_input: Any = None,
    node_outputs: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Any] | None = None,
) -> Any:
    if isinstance(ref, str):
        ref = parse_source_ref(ref)

    outputs = node_outputs or {}

    match ref.kind:
        case SourceKind.run_input:
            val = run_input
            for seg in ref.path:
                if isinstance(val, Mapping) and seg in val:
                    val = val[seg]
                else:
                    raise ResolutionError(
                        f"Field '{seg}' not found in run_input (type: {type(val).__name__})"
                    )
            return val

        case SourceKind.node_output:
            if ref.node_id is None or ref.node_id not in outputs:
                raise ResolutionError(
                    f"Output for node '{ref.node_id}' is not available"
                )
            val = outputs[ref.node_id]
            for seg in ref.path:
                if isinstance(val, Mapping) and seg in val:
                    val = val[seg]
                else:
                    raise ResolutionError(
                        f"Field '{seg}' not found in output of node '{ref.node_id}' (type: {type(val).__name__})"
                    )
            return val

        case SourceKind.artifact:
            if (
                artifacts is not None
                and ref.artifact_id is not None
                and ref.artifact_id in artifacts
            ):
                return artifacts[ref.artifact_id]
            raise ResolutionError(
                f"Artifact '{ref.artifact_id}' resolution not available"
            )


def resolve_node_input(
    edge: EdgeSpec | None,
    *,
    run_input: Any = None,
    node_outputs: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Any] | None = None,
) -> Any:
    outputs = node_outputs or {}

    if edge is None:
        return run_input

    if not edge.input_mapping:
        if edge.from_ in outputs:
            return outputs[edge.from_]
        return {}

    result: dict[str, Any] = {}
    for mapping in edge.input_mapping:
        val = resolve_source_ref(
            mapping.from_,
            run_input=run_input,
            node_outputs=outputs,
            artifacts=artifacts,
        )
        result[mapping.to] = val

    return result