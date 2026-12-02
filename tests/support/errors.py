from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError
from pydantic_core import ErrorDetails


def error_locs(exc: ValidationError) -> list[tuple[str | int, ...]]:
    return [err["loc"] for err in exc.errors()]


def find_error(
    exc: ValidationError,
    loc: Sequence[str | int] | str,
) -> ErrorDetails | None:
    target_loc = (loc,) if isinstance(loc, str) else tuple(loc)
    for err in exc.errors():
        if err["loc"] == target_loc:
            return err
    return None


def assert_has_error(
    exc: ValidationError,
    loc: Sequence[str | int] | str,
    *,
    err_type: str | None = None,
    msg_contains: str | None = None,
) -> None:
    err = find_error(exc, loc)
    target_loc = (loc,) if isinstance(loc, str) else tuple(loc)

    if err is None:
        existing_locs = error_locs(exc)
        raise AssertionError(
            f"Expected error at loc {target_loc}, but it was not found. "
            f"Existing error locations: {existing_locs}"
        )

    if err_type is not None and err.get("type") != err_type:
        raise AssertionError(
            f"Expected error type '{err_type}' at loc {target_loc}, "
            f"but got '{err.get('type')}' (message: '{err.get('msg')}')"
        )

    if msg_contains is not None and msg_contains not in err.get("msg", ""):
        raise AssertionError(
            f"Expected message at loc {target_loc} to contain '{msg_contains}', "
            f"but got '{err.get('msg')}'"
        )