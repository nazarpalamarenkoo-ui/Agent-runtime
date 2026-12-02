import math
from enum import StrEnum
from typing import Any, Final, Self

from pydantic import Field, model_validator

from agent_runtime.contracts.base import (
    JsonData,
    SpecId,
    StrictInt,
    StrictModel,
    find_duplicates,
)
from agent_runtime.contracts.refs import (
    PathSegment,
    SourceKind,
    SourceRefField,
)

MAX_BACK_EDGE_TRAVERSALS: Final[int] = 100


def _is_number(val: Any) -> bool:
    return isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(val)


def _is_scalar(val: Any) -> bool:
    if isinstance(val, bool | str):
        return True
    if isinstance(val, int | float):
        return math.isfinite(val)
    return False


class PredicateOp(StrEnum):
    eq = "eq"
    ne = "ne"
    gt = "gt"
    gte = "gte"
    lt = "lt"
    lte = "lte"
    in_ = "in"
    contains = "contains"
    exists = "exists"


class Predicate(StrictModel):
    field: SourceRefField
    op: PredicateOp
    value: JsonData = None

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.field.kind == SourceKind.artifact:
            raise ValueError(
                "Predicate field cannot reference an artifact: inspecting artifact internals is not supported"
            )

        if self.op == PredicateOp.exists:
            if self.value is not None:
                raise ValueError("Predicate with op 'exists' must not specify a value (value must be None)")
            return self

        if self.value is None:
            raise ValueError(f"Predicate with op '{self.op.value}' requires a non-None value")

        if self.op in (PredicateOp.gt, PredicateOp.gte, PredicateOp.lt, PredicateOp.lte):
            if not _is_number(self.value):
                raise ValueError(
                    f"Predicate with op '{self.op.value}' requires a finite numeric value (not bool, NaN, or inf)"
                )

        elif self.op in (PredicateOp.eq, PredicateOp.ne, PredicateOp.contains):
            if not _is_scalar(self.value):
                raise ValueError(
                    f"Predicate with op '{self.op.value}' requires a scalar value (str, finite number, or bool)"
                )

        elif self.op == PredicateOp.in_:
            if not isinstance(self.value, list) or len(self.value) == 0:
                raise ValueError("Predicate with op 'in' requires a non-empty list of scalars")
            if not all(_is_scalar(item) for item in self.value):
                raise ValueError(
                    "All elements in 'in' predicate value list must be scalars (str, finite number, or bool)"
                )

        return self


class InputMapping(StrictModel):
    to: PathSegment
    from_: SourceRefField = Field(alias="from")


class BackEdgeAction(StrEnum):
    fail = "fail"
    fallback = "fallback"
    escalate = "escalate"


class BackEdgePolicy(StrictModel):
    max_traversals: StrictInt = Field(ge=1, le=MAX_BACK_EDGE_TRAVERSALS)
    on_exhausted: BackEdgeAction = BackEdgeAction.fail
    fallback_node: SpecId | None = None

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.on_exhausted == BackEdgeAction.fallback:
            if self.fallback_node is None:
                raise ValueError("fallback_node is required when on_exhausted is 'fallback'")
        else:
            if self.fallback_node is not None:
                raise ValueError(
                    f"fallback_node must be None when on_exhausted is '{self.on_exhausted.value}'"
                )

        return self


class EdgeSpec(StrictModel):
    from_: SpecId = Field(alias="from")
    to: SpecId
    input_mapping: tuple[InputMapping, ...] = ()
    condition: Predicate | None = None
    is_default: bool = False
    back_edge: BackEdgePolicy | None = None

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.from_ == self.to:
            raise ValueError(
                f"Self-referencing edges are not allowed: 'from' ({self.from_}) and 'to' ({self.to}) cannot be the same"
            )

        to_keys = [mapping.to for mapping in self.input_mapping]
        duplicates = find_duplicates(to_keys)
        if duplicates:
            raise ValueError(
                f"Duplicate destination keys 'to' in input_mapping: {sorted(duplicates)}"
            )

        if self.is_default and self.condition is not None:
            raise ValueError(
                "is_default and condition are mutually exclusive: a default edge cannot have a condition"
            )

        return self