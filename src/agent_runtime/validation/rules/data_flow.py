from collections.abc import Mapping
from typing import Any

from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.nodes import ConditionNode, InputNode, ParallelNode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.refs import SourceKind, SourceRef, format_source_ref
from agent_runtime.validation.graph import ancestors_map, build_predecessors, topological_order
from agent_runtime.validation.issues import Issue, IssueCode, IssuePath, error, warning
from agent_runtime.validation.schema_resolver import (
    LookupStatus,
    MissingReason,
    SchemaInvalid,
    SchemaNotFound,
    SchemaResolver,
    lookup_path,
)


def check_data_flow(spec: PipelineSpec, resolver: SchemaResolver | None = None) -> list[Issue]:
    issues: list[Issue] = []
    node_ids = [n.id for n in spec.nodes]
    nodes = {n.id: n for n in spec.nodes}
    routing_ids = {n.id for n in spec.nodes if isinstance(n, ConditionNode | ParallelNode)}
    input_node = next((n for n in spec.nodes if isinstance(n, InputNode)), None)

    schemas = _load_schemas(spec, resolver, issues)

    pairs = [(e.from_, e.to) for e in spec.edges if e.back_edge is None]
    topo = topological_order(node_ids, pairs)
    if topo.remaining:
        return issues
    ancestors = ancestors_map(topo.order, build_predecessors(node_ids, pairs))

    def check_ref(ref: SourceRef, path: IssuePath, edge: EdgeSpec) -> None:
        if ref.kind == SourceKind.artifact:
            return
        text = format_source_ref(ref)
        if ref.kind == SourceKind.run_input:
            schema = schemas.get(input_node.id) if input_node is not None else None
            _check_path(schema, ref, text, path, issues)
            return

        assert ref.node_id is not None
        available = ancestors.get(edge.from_, frozenset()) | {edge.from_}
        if ref.node_id not in nodes:
            issues.append(
                error(IssueCode.source_not_available, path, f"Source '{text}': node '{ref.node_id}' does not exist")
            )
        elif ref.node_id not in available:
            issues.append(
                error(
                    IssueCode.source_not_available,
                    path,
                    f"Source '{text}' is not available: '{ref.node_id}' is neither the "
                    f"'from' node of edge '{edge.from_}' -> '{edge.to}' nor one of its ancestors",
                )
            )
        elif ref.node_id in routing_ids:
            issues.append(
                error(
                    IssueCode.source_is_routing_node,
                    path,
                    f"Source '{text}': node '{ref.node_id}' (condition/parallel) has no output; "
                    "reference one of its ancestors instead",
                )
            )
        else:
            _check_path(schemas.get(ref.node_id), ref, text, path, issues)

    for i, edge in enumerate(spec.edges):
        for j, mapping in enumerate(edge.input_mapping):
            check_ref(mapping.from_, ("edges", i, "input_mapping", j, "from"), edge)
        if edge.condition is not None:
            check_ref(edge.condition.field, ("edges", i, "condition", "field"), edge)
    return issues


def _load_schemas(
    spec: PipelineSpec, resolver: SchemaResolver | None, issues: list[Issue]
) -> dict[str, Mapping[str, Any]]:
    schemas: dict[str, Mapping[str, Any]] = {}
    if resolver is None:
        return schemas
    by_ref: dict[str, Mapping[str, Any] | None] = {}
    for i, node in enumerate(spec.nodes):
        ref = getattr(node, "output_schema", None)
        if ref is None:
            continue
        path: IssuePath = ("nodes", i, "output_schema", "$ref")
        if ref.ref not in by_ref:
            try:
                by_ref[ref.ref] = resolver.resolve(ref)
            except SchemaNotFound as err:
                by_ref[ref.ref] = None
                issues.append(
                    error(
                        IssueCode.schema_file_not_found,
                        path,
                        f"Schema '{ref.ref}' of node '{node.id}' was not found: {err}",
                    )
                )
            except SchemaInvalid as err:
                by_ref[ref.ref] = None
                issues.append(
                    error(
                        IssueCode.schema_file_invalid,
                        path,
                        f"Schema '{ref.ref}' of node '{node.id}' is invalid: {err}",
                    )
                )
        loaded = by_ref[ref.ref]
        if loaded is not None:
            schemas[node.id] = loaded
    return schemas


def _check_path(
    schema: Mapping[str, Any] | None, ref: SourceRef, text: str, path: IssuePath, issues: list[Issue]
) -> None:
    if schema is None or not ref.path:
        return
    result = lookup_path(schema, ref.path)
    if result.status != LookupStatus.missing:
        return
    field = ".".join(ref.path[: result.at + 1])
    if result.reason == MissingReason.not_an_object:
        parent = ".".join(ref.path[: result.at])
        owner = f"field '{parent}'" if parent else "the source value"
        issues.append(
            error(
                IssueCode.source_path_not_found,
                path,
                f"Source '{text}': {owner} is not an object, so it cannot have a field '{ref.path[result.at]}'",
            )
        )
    elif result.reason == MissingReason.closed_schema:
        issues.append(
            error(
                IssueCode.source_path_not_found,
                path,
                f"Source '{text}': field '{field}' does not exist in the schema, which is closed (additionalProperties: false)",
            )
        )
    else:
        issues.append(
            warning(
                IssueCode.source_path_maybe_missing,
                path,
                f"Source '{text}': field '{field}' is not declared in the schema; the schema is open, so it may be absent at runtime",
            )
        )