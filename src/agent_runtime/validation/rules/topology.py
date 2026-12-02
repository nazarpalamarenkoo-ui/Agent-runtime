from agent_runtime.contracts.nodes import InputNode, OutputNode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.validation.graph import build_predecessors, build_successors, reachable
from agent_runtime.validation.issues import Issue, IssueCode, error, warning


def check_topology(spec: PipelineSpec) -> list[Issue]:
    issues: list[Issue] = []
    node_ids = [n.id for n in spec.nodes]
    input_ids = [n.id for n in spec.nodes if isinstance(n, InputNode)]
    output_ids = [n.id for n in spec.nodes if isinstance(n, OutputNode)]

    if len(input_ids) != 1:
        issues.append(
            error(
                IssueCode.input_node_count,
                ("nodes",),
                f"Exactly one 'input' node is required, found {len(input_ids)}",
            )
        )
    if not output_ids:
        issues.append(
            error(
                IssueCode.no_output_node,
                ("nodes",),
                "At least one 'output' node is required",
            )
        )

    input_set, output_set = set(input_ids), set(output_ids)
    for i, edge in enumerate(spec.edges):
        if edge.to in input_set:
            issues.append(
                error(
                    IssueCode.edge_into_input,
                    ("edges", i, "to"),
                    f"Edges cannot enter the input node '{edge.to}'",
                )
            )
        if edge.from_ in output_set:
            issues.append(
                error(
                    IssueCode.edge_from_output,
                    ("edges", i, "from"),
                    f"Edges cannot leave the output node '{edge.from_}'",
                )
            )

    pairs = [(e.from_, e.to) for e in spec.edges]
    if len(input_ids) == 1:
        forward = reachable(input_ids, build_successors(node_ids, pairs))
        for i, node in enumerate(spec.nodes):
            if node.id not in forward:
                issues.append(
                    error(
                        IssueCode.unreachable_from_input,
                        ("nodes", i),
                        f"Node '{node.id}' is not reachable from the input node",
                    )
                )
    if output_ids:
        backward = reachable(output_ids, build_predecessors(node_ids, pairs))
        for i, node in enumerate(spec.nodes):
            if node.id not in backward:
                issues.append(
                    error(
                        IssueCode.cannot_reach_output,
                        ("nodes", i),
                        f"Node '{node.id}' cannot reach any output node",
                    )
                )

    by_pair: dict[tuple[str, str], list[int]] = {}
    for i, edge in enumerate(spec.edges):
        earlier = by_pair.setdefault((edge.from_, edge.to), [])
        for j in earlier:
            other = spec.edges[j]
            if other.condition == edge.condition and other.is_default == edge.is_default:
                issues.append(
                    warning(
                        IssueCode.duplicate_edge,
                        ("edges", i),
                        f"Edge '{edge.from_}' -> '{edge.to}' duplicates edge #{j}; graph analysis treats them as one",
                    )
                )
                break
        earlier.append(i)
    return issues