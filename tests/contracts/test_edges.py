from pydantic import ValidationError
import pytest

from agent_runtime.contracts.edges import (
    BackEdgeAction,
    BackEdgePolicy,
    EdgeSpec,
    InputMapping,
    Predicate,
    PredicateOp,
)
from agent_runtime.contracts.refs import SourceRef


def test_predicate_op_enum() -> None:
    assert PredicateOp.in_.value == "in"
    assert PredicateOp.eq == "eq"
    assert PredicateOp.exists == "exists"


def test_predicate_artifact_inspection_forbidden() -> None:
    with pytest.raises(ValidationError, match="Predicate field cannot reference an artifact"):
        Predicate.model_validate({"field": "artifact:pdf_report", "op": PredicateOp.exists})


def test_predicate_exists_invariants() -> None:
    pred = Predicate.model_validate({"field": "run.input.flag", "op": PredicateOp.exists})
    assert pred.value is None

    with pytest.raises(ValidationError, match="must not specify a value"):
        Predicate.model_validate({"field": "run.input.flag", "op": PredicateOp.exists, "value": True})


def test_predicate_requires_value_for_other_ops() -> None:
    with pytest.raises(ValidationError, match="requires a non-None value"):
        Predicate.model_validate({"field": "run.input.score", "op": PredicateOp.eq, "value": None})


@pytest.mark.parametrize("op", [PredicateOp.gt, PredicateOp.gte, PredicateOp.lt, PredicateOp.lte])
def test_predicate_numeric_invariants(op: PredicateOp) -> None:
    p = Predicate.model_validate({"field": "run.input.score", "op": op, "value": 42})
    assert p.value == 42

    with pytest.raises(ValidationError, match="requires a finite numeric value"):
        Predicate.model_validate({"field": "run.input.score", "op": op, "value": True})

    with pytest.raises(ValidationError, match="requires a finite numeric value"):
        Predicate.model_validate({"field": "run.input.score", "op": op, "value": "42"})

    with pytest.raises(ValidationError, match="requires a finite numeric value"):
        Predicate.model_validate({"field": "run.input.score", "op": op, "value": float("inf")})


def test_predicate_scalar_invariants() -> None:
    assert Predicate.model_validate({"field": "run.input.tag", "op": PredicateOp.eq, "value": "dev"}).value == "dev"
    assert Predicate.model_validate({"field": "run.input.tag", "op": PredicateOp.eq, "value": 10}).value == 10
    assert Predicate.model_validate({"field": "run.input.tag", "op": PredicateOp.eq, "value": False}).value is False

    with pytest.raises(ValidationError, match="requires a scalar value"):
        Predicate.model_validate({"field": "run.input.tag", "op": PredicateOp.eq, "value": ["dev"]})

    with pytest.raises(ValidationError, match="requires a scalar value"):
        Predicate.model_validate({"field": "run.input.tag", "op": PredicateOp.eq, "value": {"a": 1}})


def test_predicate_in_invariants() -> None:
    p = Predicate.model_validate({"field": "run.input.category", "op": PredicateOp.in_, "value": ["tech", "finance", 1]})
    assert p.value == ["tech", "finance", 1]

    with pytest.raises(ValidationError, match="requires a non-empty list of scalars"):
        Predicate.model_validate({"field": "run.input.category", "op": PredicateOp.in_, "value": []})

    with pytest.raises(ValidationError, match="must be scalars"):
        Predicate.model_validate({"field": "run.input.category", "op": PredicateOp.in_, "value": ["tech", {}]})


def test_input_mapping_serialization() -> None:
    mapping = InputMapping.model_validate({"to": "param_a", "from": "run.input.raw_a"})
    assert mapping.to == "param_a"
    assert isinstance(mapping.from_, SourceRef)

    dumped = mapping.model_dump()
    assert "from" in dumped
    assert "from_" not in dumped


def test_back_edge_policy_invariants() -> None:
    policy_fail = BackEdgePolicy(max_traversals=5, on_exhausted=BackEdgeAction.fail)
    assert policy_fail.fallback_node is None

    with pytest.raises(ValidationError, match="fallback_node is required"):
        BackEdgePolicy(max_traversals=5, on_exhausted=BackEdgeAction.fallback, fallback_node=None)

    with pytest.raises(ValidationError, match="fallback_node must be None"):
        BackEdgePolicy(
            max_traversals=5,
            on_exhausted=BackEdgeAction.fail,
            fallback_node="node-recovery",
        )


def test_edge_spec_invariants() -> None:
    with pytest.raises(ValidationError, match="Self-referencing edges are not allowed"):
        EdgeSpec.model_validate({"from": "node-a", "to": "node-a"})

    with pytest.raises(ValidationError, match="Duplicate destination keys 'to'"):
        EdgeSpec.model_validate({
            "from": "node-a",
            "to": "node-b",
            "input_mapping": [
                {"to": "x", "from": "run.input.val1"},
                {"to": "x", "from": "run.input.val2"},
            ],
        })

    cond = Predicate.model_validate({"field": "run.input.ok", "op": PredicateOp.eq, "value": True})
    with pytest.raises(ValidationError, match="mutually exclusive"):
        EdgeSpec.model_validate({
            "from": "node-a",
            "to": "node-b",
            "is_default": True,
            "condition": cond,
        })