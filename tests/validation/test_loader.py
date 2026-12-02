import json
from pathlib import Path
from typing import Any

import pytest

from agent_runtime.validation.issues import IssueCode as C
from agent_runtime.validation.loader import (
    LoadResult,
    load_pipeline_data,
    load_pipeline_file,
    load_pipeline_text,
)
from tests.support.validation_builder import valid_pipeline_dict


def codes(result: LoadResult) -> list[C]:
    return [issue.code for issue in result.report.issues]


@pytest.fixture
def pipeline_dir(tmp_path: Path) -> Path:
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "work.json").write_text('{"type": "object"}', encoding="utf-8")
    return tmp_path


def write(directory: Path, payload: bytes | str, name: str = "p.json") -> Path:
    file = directory / name
    if isinstance(payload, str):
        file.write_text(payload, encoding="utf-8")
    else:
        file.write_bytes(payload)
    return file


def test_valid_file_loads(pipeline_dir: Path) -> None:
    result = load_pipeline_file(write(pipeline_dir, json.dumps(valid_pipeline_dict())))

    assert result.ok and result.spec is not None and not result.report.issues


def test_utf8_bom_is_accepted(pipeline_dir: Path) -> None:
    payload = b"\xef\xbb\xbf" + json.dumps(valid_pipeline_dict()).encode("utf-8")

    assert load_pipeline_file(write(pipeline_dir, payload)).ok


def test_file_larger_than_limit(pipeline_dir: Path) -> None:
    file = write(pipeline_dir, json.dumps(valid_pipeline_dict()))

    assert codes(load_pipeline_file(file, max_bytes=10)) == [C.file_too_large]


def test_missing_file(pipeline_dir: Path) -> None:
    assert codes(load_pipeline_file(pipeline_dir / "nope.json")) == [C.file_unreadable]


def test_directory_instead_of_file(pipeline_dir: Path) -> None:
    assert codes(load_pipeline_file(pipeline_dir)) == [C.file_unreadable]


def test_non_utf8_file(pipeline_dir: Path) -> None:
    assert codes(load_pipeline_file(write(pipeline_dir, b"\xff\xfe\x00bad"))) == [C.invalid_encoding]


@pytest.mark.parametrize("text", ["{oops", '{"a": NaN}', '{"a": Infinity}', "", '{"a": 1,}'])
def test_invalid_json(text: str) -> None:
    assert codes(load_pipeline_text(text, resolver=None)) == [C.invalid_json]


def test_deeply_nested_json_is_an_issue_not_a_crash() -> None:
    assert codes(load_pipeline_text("[" * 100_000, resolver=None)) == [C.invalid_json]


def test_duplicate_keys_are_reported_with_the_key_name() -> None:
    result = load_pipeline_text('{"schema_version": 1, "pipeline": {"id": "a", "id": "b"}}', resolver=None)

    assert result.spec is None
    assert codes(result) == [C.duplicate_json_key]
    assert "'id'" in result.report.issues[0].message


@pytest.mark.parametrize("text", ["[1]", '"text"', "42", "null"])
def test_root_must_be_an_object(text: str) -> None:
    assert codes(load_pipeline_text(text, resolver=None)) == [C.root_not_object]


@pytest.mark.parametrize(("payload", "expected"), [
    ({}, C.schema_version_missing),
    ({"schema_version": "1"}, C.schema_version_invalid),
    ({"schema_version": 1.0}, C.schema_version_invalid),
    ({"schema_version": True}, C.schema_version_invalid),
    ({"schema_version": None}, C.schema_version_invalid),
    ({"schema_version": 2}, C.schema_version_too_new),
    ({"schema_version": 0}, C.schema_version_too_old),
])
def test_schema_version_is_checked_before_model_validation(payload: dict[str, Any], expected: C) -> None:
    result = load_pipeline_data(payload, resolver=None)

    assert codes(result) == [expected]
    assert result.report.issues[0].path == ("schema_version",)


def test_pydantic_errors_become_issues_without_copying_the_input() -> None:
    data = valid_pipeline_dict()
    data["nodes"][1]["agent_id"] = "bad id!" * 1000

    result = load_pipeline_data(data, resolver=None)

    assert result.spec is None
    issue = result.report.issues[0]
    assert issue.code == C.schema_error
    assert issue.path[:2] == ("nodes", 1)
    assert "bad id!bad id!" not in issue.message


def test_validator_report_is_part_of_the_result() -> None:
    data = valid_pipeline_dict()
    data["edges"].append({"from": "work", "to": "ghost"})

    result = load_pipeline_data(data, resolver=None)

    assert result.spec is not None
    assert not result.ok
    assert C.unknown_node in codes(result)


def test_file_loader_checks_schemas_next_to_the_file_by_default(tmp_path: Path) -> None:
    result = load_pipeline_file(write(tmp_path, json.dumps(valid_pipeline_dict())))

    assert codes(result) == [C.schema_file_not_found]


def test_structure_only_mode_must_be_explicit() -> None:
    result = load_pipeline_data(valid_pipeline_dict(), resolver=None)

    assert result.ok

    with pytest.raises(TypeError):
        load_pipeline_data(valid_pipeline_dict())  # type: ignore[call-arg]