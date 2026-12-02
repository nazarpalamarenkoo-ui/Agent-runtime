from pathlib import Path

import pytest

from agent_runtime.validation.json_io import (
    FileMissing,
    FileTooLarge,
    FileUnreadable,
    InvalidEncoding,
    loads_strict,
    read_text_limited,
)


def test_reads_text_and_strips_bom(tmp_path: Path) -> None:
    file = tmp_path / "a.json"
    file.write_bytes(b"\xef\xbb\xbf" + "привіт".encode())

    assert read_text_limited(file, 100) == "привіт"


def test_exact_limit_is_allowed_and_one_over_is_not(tmp_path: Path) -> None:
    file = tmp_path / "a.txt"
    file.write_bytes(b"x" * 10)

    assert read_text_limited(file, 10) == "x" * 10
    with pytest.raises(FileTooLarge) as info:
        read_text_limited(file, 9)
    assert info.value.max_bytes == 9


def test_typed_errors(tmp_path: Path) -> None:
    with pytest.raises(FileMissing):
        read_text_limited(tmp_path / "missing.txt", 10)
    with pytest.raises(FileUnreadable):
        read_text_limited(tmp_path, 10_000_000)  # a directory
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(InvalidEncoding):
        read_text_limited(bad, 10)


def test_loads_strict_reports_duplicates_in_order() -> None:
    value, duplicates = loads_strict('{"a": 1, "b": {"x": 1, "x": 2}, "a": 3, "b2": 0}')

    assert value["a"] == 3  # last wins, like json.loads, but we also report it
    assert duplicates == ("x", "a")


def test_loads_strict_rejects_non_finite_constants() -> None:
    for text in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="not allowed"):
            loads_strict(text)
