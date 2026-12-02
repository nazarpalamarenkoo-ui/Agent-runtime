from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.nodes import ConditionNode, MergeNode, ParallelNode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.validation.graph import build_successors, reachable
from agent_runtime.validation.issues import Issue, IssueCode, error, warning


def check_routing(spec: PipelineSpec) -> list[Issue]:
    issues: list[Issue] = []
    node_ids = [n.id for n in spec.nodes]
    condition_ids = {n.id for n in spec.nodes if isinstance(n, ConditionNode)}
    merge_ids = {n.id for n in spec.nodes if isinstance(n, MergeNode)}

    outgoing: dict[str, list[tuple[int, EdgeSpec]]] = {nid: [] for nid in node_ids}
    incoming_count: dict[str, int] = dict.fromkeys(node_ids, 0)
    for i, edge in enumerate(spec.edges):
        outgoing.setdefault(edge.from_, []).append((i, edge))
        incoming_count[edge.to] = incoming_count.get(edge.to, 0) + 1

    for i, edge in enumerate(spec.edges):
        from_condition = edge.from_ in condition_ids
        if edge.condition is not None and not from_condition:
            issues.append(
                error(
                    IssueCode.condition_on_non_condition_node,
                    ("edges", i, "condition"),
                    f"'condition' is only allowed on edges leaving a condition node; '{edge.from_}' is not one",
                )
            )
        if edge.is_default and not from_condition:
            issues.append(
                error(
                    IssueCode.default_on_non_condition_node,
                    ("edges", i, "is_default"),
                    f"'is_default' is only allowed on edges leaving a condition node; '{edge.from_}' is not one",
                )
            )
        if edge.back_edge is not None and not from_condition:
            issues.append(
                error(
                    IssueCode.back_edge_not_from_condition,
                    ("edges", i, "back_edge"),
                    f"'back_edge' is only allowed on edges leaving a condition node; '{edge.from_}' is not one "
                    "(an unconditional back-edge always loops until its traversal limit is exhausted)",
                )
            )

    for idx, node in enumerate(spec.nodes):
        if not isinstance(node, ConditionNode):
            continue
        out = outgoing[node.id]
        for i, edge in out:
            if edge.condition is None and not edge.is_default:
                issues.append(
                    error(
                        IssueCode.condition_branch_without_predicate,
                        ("edges", i),
                        f"Edge '{node.id}' -> '{edge.to}' leaves a condition node but has neither 'condition' nor 'is_default'",
                    )
                )
        defaults = [i for i, edge in out if edge.is_default]
        for i in defaults[1:]:
            issues.append(
                error(
                    IssueCode.multiple_default_edges,
                    ("edges", i, "is_default"),
                    f"Condition node '{node.id}' has more than one default edge",
                )
            )
        if out and not defaults:
            issues.append(
                warning(
                    IssueCode.missing_default_edge,
                    ("nodes", idx),
                    f"Condition node '{node.id}' has no default edge; what the engine does "
                    "when no branch matches must be defined by the spec document",
                )
            )

    forward = build_successors(node_ids, [(e.from_, e.to) for e in spec.edges if e.back_edge is None])
    for idx, node in enumerate(spec.nodes):
        if not isinstance(node, ParallelNode):
            continue
        branches = [edge for _, edge in outgoing[node.id] if edge.condition is None and not edge.is_default]
        if len(branches) < 2:
            issues.append(
                error(
                    IssueCode.parallel_too_few_branches,
                    ("nodes", idx),
                    f"Parallel node '{node.id}' needs at least two unconditional branches, found {len(branches)}",
                )
            )
            continue
        common: set[str] | None = None
        for edge in branches:
            merges = set(reachable([edge.to], forward)) & merge_ids
            common = merges if common is None else common & merges
        if not common:
            issues.append(
                error(
                    IssueCode.parallel_no_common_merge,
                    ("nodes", idx),
                    f"Branches of parallel node '{node.id}' do not converge on a common merge node",
                )
            )

    for idx, node in enumerate(spec.nodes):
        if isinstance(node, MergeNode) and incoming_count.get(node.id, 0) < 2:
            issues.append(
                error(
                    IssueCode.merge_too_few_inputs,
                    ("nodes", idx),
                    f"Merge node '{node.id}' needs at least two incoming edges, found {incoming_count.get(node.id, 0)}",
                )
            )
    return issues