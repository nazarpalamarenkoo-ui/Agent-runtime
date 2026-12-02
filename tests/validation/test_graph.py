from hypothesis import given
from hypothesis import strategies as st
import pytest

from agent_runtime.validation.graph import (
    ancestors_map,
    build_predecessors,
    build_successors,
    find_cycle,
    reachable,
    topological_order,
)


@st.composite
def dags(draw: st.DrawFn) -> tuple[list[str], list[tuple[str, str]]]:
    size = draw(st.integers(min_value=1, max_value=12))
    ids = [f"n{i}" for i in range(size)]
    hidden_order = draw(st.permutations(ids))
    edges = [
        (hidden_order[i], hidden_order[j])
        for i in range(size)
        for j in range(i + 1, size)
        if draw(st.booleans())
    ]
    return list(draw(st.permutations(ids))), edges


@st.composite
def arbitrary_graphs(draw: st.DrawFn) -> tuple[list[str], list[tuple[str, str]]]:
    size = draw(st.integers(min_value=1, max_value=8))
    ids = [f"n{i}" for i in range(size)]
    pairs = [(a, b) for a in ids for b in ids if a != b]
    return ids, draw(st.lists(st.sampled_from(pairs), max_size=20)) if pairs else []


@given(dags())
def test_kahn_order_is_topological(dag: tuple[list[str], list[tuple[str, str]]]) -> None:
    ids, edges = dag
    result = topological_order(ids, edges)

    position = {node: i for i, node in enumerate(result.order)}
    assert not result.remaining
    assert sorted(result.order) == sorted(ids)
    assert all(position[a] < position[b] for a, b in edges)


@given(dags())
def test_ancestors_equal_backward_reachability(dag: tuple[list[str], list[tuple[str, str]]]) -> None:
    ids, edges = dag
    predecessors = build_predecessors(ids, edges)
    ancestors = ancestors_map(topological_order(ids, edges).order, predecessors)

    for node in ids:
        assert ancestors[node] == reachable([node], predecessors) - {node}


@given(arbitrary_graphs())
def test_find_cycle_returns_a_closed_path_of_real_edges(graph: tuple[list[str], list[tuple[str, str]]]) -> None:
    ids, edges = graph
    result = topological_order(ids, edges)

    if not result.remaining:
        pairs = set(edges)
        position = {node: i for i, node in enumerate(result.order)}
        assert all(position[a] < position[b] for a, b in pairs)
        return

    cycle = find_cycle(result.remaining, build_predecessors(ids, edges))

    real_edges = set(edges)
    assert len(cycle) >= 3
    assert cycle[0] == cycle[-1]
    assert all(step in real_edges for step in zip(cycle, cycle[1:], strict=False))
    assert set(cycle) <= result.remaining


@given(arbitrary_graphs())
def test_results_are_deterministic(graph: tuple[list[str], list[tuple[str, str]]]) -> None:
    ids, edges = graph
    assert topological_order(ids, edges) == topological_order(ids, edges)


def test_unknown_ids_are_ignored_and_duplicates_merge() -> None:
    assert build_successors(["a"], [("a", "x"), ("y", "a")]) == {"a": ()}
    assert build_successors(["a", "b"], [("a", "b"), ("a", "b")]) == {"a": ("b",), "b": ()}


def test_cycle_has_the_shape_a_b_c_a() -> None:
    edges = [("a", "b"), ("b", "c"), ("c", "a")]
    topo = topological_order(["a", "b", "c"], edges)

    assert find_cycle(topo.remaining, build_predecessors(["a", "b", "c"], edges)) == ("a", "b", "c", "a")


def test_find_cycle_on_empty_remainder() -> None:
    assert find_cycle(frozenset(), {}) == ()