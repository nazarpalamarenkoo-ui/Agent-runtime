from datetime import UTC, datetime, timedelta, timezone
import math

from pydantic import BaseModel, Field, ValidationError
import pytest

from agent_runtime.contracts.base import (
    SpecId,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
    UtcDatetime,
    find_duplicates,
)


class DummyUtcModel(BaseModel):
    dt: UtcDatetime


class DummyNumericModel(BaseModel):
    strict_int: StrictInt = Field(ge=1, le=10)
    strict_float: StrictFiniteFloat = Field(ge=0.0)


class DummyStrict(StrictModel):
    name: str
    aliased: str = Field(alias="aliased_field")


def test_validate_and_normalize_utc() -> None:
    now_utc = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    m1 = DummyUtcModel(dt=now_utc)
    assert m1.dt == now_utc
    assert m1.dt.tzinfo == UTC

    plus_two = timezone(datetime.now().astimezone().utcoffset() or timedelta(0))
    custom_dt = datetime(2026, 1, 1, 14, 0, tzinfo=plus_two)
    m2 = DummyUtcModel(dt=custom_dt)
    assert m2.dt.tzinfo == UTC

    with pytest.raises(ValidationError, match="Datetime must be timezone-aware"):
        DummyUtcModel(dt=datetime(2026, 1, 1, 12, 0))


def test_find_duplicates() -> None:
    assert find_duplicates([]) == []
    assert find_duplicates(["a", "b", "c"]) == []
    assert set(find_duplicates(["a", "b", "a", "c", "b"])) == {"a", "b"}
    assert find_duplicates(["x", "x", "x"]) == ["x"]


def test_strict_int_validation() -> None:
    assert DummyNumericModel(strict_int=5, strict_float=1.0).strict_int == 5

    with pytest.raises(ValidationError):
        DummyNumericModel.model_validate({"strict_int": True, "strict_float": 1.0})

    with pytest.raises(ValidationError):
        DummyNumericModel.model_validate({"strict_int": 5.5, "strict_float": 1.0})

    with pytest.raises(ValidationError):
        DummyNumericModel.model_validate({"strict_int": "5", "strict_float": 1.0})


def test_strict_finite_float_validation() -> None:
    m = DummyNumericModel(strict_int=1, strict_float=180)
    assert m.strict_float == 180.0
    assert isinstance(m.strict_float, float)

    with pytest.raises(ValidationError, match="Boolean values are forbidden"):
        DummyNumericModel.model_validate({"strict_int": 1, "strict_float": True})

    with pytest.raises(ValidationError, match="Input should be a valid number"):
        DummyNumericModel.model_validate({"strict_int": 1, "strict_float": "10.5"})

    with pytest.raises(ValidationError, match="NaN and Infinity values are forbidden"):
        DummyNumericModel(strict_int=1, strict_float=float("nan"))

    with pytest.raises(ValidationError, match="NaN and Infinity values are forbidden"):
        DummyNumericModel(strict_int=1, strict_float=float("inf"))


class DummySpecIdModel(BaseModel):
    id: SpecId


@pytest.mark.parametrize(
    "valid_id",
    ["a", "step-1", "Step_2", "agent-worker_01", "A" * 64],
)
def test_spec_id_valid(valid_id: str) -> None:
    assert DummySpecIdModel(id=valid_id).id == valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        "", 
        "1step",  
        "-step",  
        "_step",  
        "step 1", 
        "step.1",  
        "a" * 65,  
    ],
)
def test_spec_id_invalid(invalid_id: str) -> None:
    with pytest.raises(ValidationError):
        DummySpecIdModel(id=invalid_id)


def test_strict_model_behavior() -> None:
    with pytest.raises(ValidationError):
        DummyStrict.model_validate({"name": "test", "aliased_field": "val", "extra": "not_allowed"})

    m = DummyStrict.model_validate({"name": "test", "aliased_field": "val"})
    with pytest.raises(ValidationError):
        m.name = "new_name"

    m_by_name = DummyStrict.model_validate({"name": "test", "aliased": "val"})
    assert m_by_name.aliased == "val"
    dumped = m_by_name.model_dump()
    assert "aliased_field" in dumped
    assert "aliased" not in dumped