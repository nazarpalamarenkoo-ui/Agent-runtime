from collections.abc import Mapping, Sequence
import math
from typing import Any

from agent_runtime.contracts.edges import EdgeSpec, Predicate, PredicateOp
from agent_runtime.engine.resolver import ResolutionError, resolve_source_ref


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(val)


def evaluate_predicate(
    predicate: Predicate,
    *,
    run_input: Any = None,
    node_outputs: Mapping[str, Any] | None = None,
) -> bool:
    """Deterministically evaluates an edge predicate, returning False on missing fields."""
    try:
        actual = resolve_source_ref(
            predicate.field,
            run_input=run_input,
            node_outputs=node_outputs,
        )
        field_exists = actual is not None
    except ResolutionError:
        actual = None
        field_exists = False

    op = predicate.op
    expected = predicate.value

    if op == PredicateOp.exists:
        return field_exists

    if not field_exists:
        return False

    match op:
        case PredicateOp.eq:
            # Auto-coerce boolean <-> string ("true"/"false")
            if isinstance(actual, bool) and isinstance(expected, str):
                exp_clean = expected.strip().lower()
                if exp_clean in ("true", "1"):
                    return actual is True
                if exp_clean in ("false", "0"):
                    return actual is False
            elif isinstance(expected, bool) and isinstance(actual, str):
                act_clean = actual.strip().lower()
                if act_clean in ("true", "1"):
                    return expected is True
                if act_clean in ("false", "0"):
                    return expected is False

            if isinstance(actual, bool) != isinstance(expected, bool):
                return False
            return actual == expected

        case PredicateOp.ne:
            if isinstance(actual, bool) and isinstance(expected, str):
                exp_clean = expected.strip().lower()
                if exp_clean in ("true", "1"):
                    return actual is not True
                if exp_clean in ("false", "0"):
                    return actual is not False
            elif isinstance(expected, bool) and isinstance(actual, str):
                act_clean = actual.strip().lower()
                if act_clean in ("true", "1"):
                    return expected is not True
                if act_clean in ("false", "0"):
                    return expected is not False

            if isinstance(actual, bool) != isinstance(expected, bool):
                return True
            return actual != expected

        case PredicateOp.gt:
            return _is_finite_number(actual) and _is_finite_number(expected) and float(actual) > float(expected)  # type: ignore[arg-type]

        case PredicateOp.gte:
            return _is_finite_number(actual) and _is_finite_number(expected) and float(actual) >= float(expected)  # type: ignore[arg-type]

        case PredicateOp.lt:
            return _is_finite_number(actual) and _is_finite_number(expected) and float(actual) < float(expected)  # type: ignore[arg-type]

        case PredicateOp.lte:
            return _is_finite_number(actual) and _is_finite_number(expected) and float(actual) <= float(expected)  # type: ignore[arg-type]

        case PredicateOp.in_:
            if not isinstance(expected, list):
                return False
            for item in expected:
                if isinstance(actual, bool) == isinstance(item, bool) and actual == item:
                    return True
            return False

        case PredicateOp.contains:
            if isinstance(actual, str) and isinstance(expected, str):
                return expected in actual
            if isinstance(actual, Sequence) and not isinstance(actual, str | bytes):
                for item in actual:
                    if isinstance(item, bool) == isinstance(expected, bool) and item == expected:
                        return True
            if isinstance(actual, Mapping) and isinstance(expected, str):
                return expected in actual
            return False

    return False


def select_condition_edge(
    outgoing_edges: Sequence[tuple[int, EdgeSpec]],
    *,
    run_input: Any = None,
    node_outputs: Mapping[str, Any] | None = None,
) -> tuple[int, EdgeSpec] | None:
    """Selects the first matching outgoing edge from a ConditionNode, or its default edge."""
    default_candidate: tuple[int, EdgeSpec] | None = None

    for edge_idx, edge in outgoing_edges:
        if edge.is_default:
            if default_candidate is None:
                default_candidate = (edge_idx, edge)
            continue

        if edge.condition is not None:
            if evaluate_predicate(
                edge.condition,
                run_input=run_input,
                node_outputs=node_outputs,
            ):
                return edge_idx, edge

    return default_candidate