import math
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Annotated, Any, Final

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
)

MAX_RELATIVE_PATH_LENGTH: Final[int] = 512


def _validate_and_normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError("Datetime must be timezone-aware (naive datetimes are forbidden)")
    return dt.astimezone(UTC)


def find_duplicates(items: Iterable[str]) -> list[str]:
    counts = Counter(items)
    return [item for item, count in counts.items() if count > 1]


def _validate_strict_finite_float(v: Any) -> float:
    if isinstance(v, bool):
        raise ValueError("Boolean values are forbidden for numeric fields")
    if not isinstance(v, int | float):
        raise ValueError(f"Input should be a valid number, got {type(v).__name__}")
    f_val = float(v)
    if not math.isfinite(f_val):
        raise ValueError("NaN and Infinity values are forbidden")
    return f_val


def validate_safe_relative_path(v: str) -> str:
    if "\0" in v:
        raise ValueError("Path cannot contain null bytes")
    if "\\" in v:
        raise ValueError("Path cannot contain backslashes; use '/' as separator")
    if ":" in v:
        raise ValueError("Path cannot contain ':' (drive letters and URI schemes are forbidden)")
    if "#" in v:
        raise ValueError("Path cannot contain '#' (URI fragments are not supported)")
    if v.startswith("/"):
        raise ValueError("Path must be a relative path, cannot start with '/'")

    segments = v.split("/")
    for segment in segments:
        if segment == "":
            raise ValueError("Path cannot contain empty segments or consecutive slashes '//'")
        if segment == ".":
            raise ValueError("Path cannot contain '.' segments")
        if segment == "..":
            raise ValueError("Path cannot contain '..' parent directory traversal")
        if segment != segment.strip():
            raise ValueError(f"Path segment '{segment}' cannot contain leading or trailing whitespace")

    return v


SpecId = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$",
        min_length=1,
        max_length=64,
    ),
]

SafeRelativePath = Annotated[
    str,
    StringConstraints(min_length=1, max_length=MAX_RELATIVE_PATH_LENGTH),
    AfterValidator(validate_safe_relative_path),
]

Sha256Hex = Annotated[
    str,
    BeforeValidator(lambda v: v.lower() if isinstance(v, str) else v),
    StringConstraints(
        pattern=r"^[0-9a-f]{64}$",
        min_length=64,
        max_length=64,
    ),
]

UtcDatetime = Annotated[datetime, AfterValidator(_validate_and_normalize_utc)]
JsonData = JsonValue

StrictInt = Annotated[int, Field(strict=True)]
StrictFiniteFloat = Annotated[float, BeforeValidator(_validate_strict_finite_float)]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        use_enum_values=False,
        serialize_by_alias=True,
    )