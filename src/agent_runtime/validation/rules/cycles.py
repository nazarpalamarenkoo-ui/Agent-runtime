from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.validation.graph import (
    build_predecessors,
    build_successors,
    find_cycle,
    reachable,
    topological_order,
)
from agent_runtime.validation.issues import Issue, IssueCode, error


def check_cycles(spec: PipelineSpec) -> list[Issue]:
    issues: list[Issue] = []
    node_ids = [n.id for n in spec.nodes]
    forward = [(i, e.from_, e.to) for i, e in enumerate(spec.edges) if e.back_edge is None]

    removed: set[tuple[str, str]] = set()
    while True:
        pairs = [(a, b) for _, a, b in forward if (a, b) not in removed]
        topo = topological_order(node_ids, pairs)
        if not topo.remaining:
            break
        cycle = find_cycle(topo.remaining, build_predecessors(node_ids, pairs))
        if len(cycle) < 2:
            break
        first = (cycle[0], cycle[1])
        edge_index = next(i for i, a, b in forward if (a, b) == first)
        issues.append(
            error(
                IssueCode.undeclared_cycle,
                ("edges", edge_index),
                f"Cycle without a declared back_edge: {' -> '.join(cycle)}. "
                "Mark one edge of this cycle as back_edge",
            )
        )
        removed.add(first)

    successors = build_successors(node_ids, [(a, b) for _, a, b in forward])
    for i, edge in enumerate(spec.edges):
        if edge.back_edge is None:
            continue
        if edge.from_ not in reachable([edge.to], successors):
            issues.append(
                error(
                    IssueCode.back_edge_not_closing_cycle,
                    ("edges", i, "back_edge"),
                    f"Edge '{edge.from_}' -> '{edge.to}' is marked back_edge, but '{edge.from_}' is not a "
                    f"descendant of '{edge.to}' in the forward graph, so it does not close a cycle",
                )
            )
    return issues