import json
import os
from pathlib import Path

import pytest

from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.validation.schema_resolver import (
    FileSchemaResolver,
    LookupStatus,
    MissingReason,
    SchemaInvalid,
    SchemaNotFound,
    lookup_path,
)


def ref(text: str) -> SchemaRef:
    return SchemaRef.model_validate({"$ref": text})


def test_resolves_a_schema_with_bom(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"type": "object"}).encode())

    assert FileSchemaResolver(tmp_path).resolve(ref("a.json")) == {"type": "object"}


def test_nested_directories(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.json").write_text("{}", encoding="utf-8")

    assert FileSchemaResolver(tmp_path).resolve(ref("sub/a.json")) == {}


def test_cache_returns_the_same_object_even_if_the_file_disappears(tmp_path: Path) -> None:
    file = tmp_path / "a.json"
    file.write_text('{"type": "object"}', encoding="utf-8")
    resolver = FileSchemaResolver(tmp_path)

    first = resolver.resolve(ref("a.json"))
    file.unlink()

    assert resolver.resolve(ref("a.json")) is first


def test_missing_file_is_not_found(tmp_path: Path) -> None:
    with pytest.raises(SchemaNotFound):
        FileSchemaResolver(tmp_path).resolve(ref("none.json"))


@pytest.mark.parametrize("content", ['{"type": 5}', "[]", "not json", '{"type": "object", "type": "object"}', "NaN"])
def test_invalid_schema_content(tmp_path: Path, content: str) -> None:
    (tmp_path / "bad.json").write_text(content, encoding="utf-8")

    with pytest.raises(SchemaInvalid):
        FileSchemaResolver(tmp_path).resolve(ref("bad.json"))


def test_non_utf8_and_oversized_schema(tmp_path: Path) -> None:
    (tmp_path / "enc.json").write_bytes(b"\xff\xfe")
    (tmp_path / "big.json").write_text(json.dumps({"description": "x" * 100}), encoding="utf-8")
    resolver = FileSchemaResolver(tmp_path, max_bytes=50)

    with pytest.raises(SchemaInvalid):
        resolver.resolve(ref("enc.json"))
    with pytest.raises(SchemaInvalid):
        resolver.resolve(ref("big.json"))


def test_symlink_escaping_the_base_dir_is_blocked(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "s.json").write_text("{}", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir()
    try:
        (base / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here (Windows needs elevated rights or developer mode)")

    with pytest.raises(SchemaInvalid, match="escapes"):
        FileSchemaResolver(base).resolve(ref("link/s.json"))


@pytest.mark.skipif(os.name == "nt", reason="file symlinks need extra rights on Windows")
def test_symlinked_file_inside_the_base_dir_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "real.json").write_text("{}", encoding="utf-8")
    try:
        (tmp_path / "alias.json").symlink_to(tmp_path / "real.json")
    except OSError:
        pytest.skip("cannot create symlinks here")

    assert FileSchemaResolver(tmp_path).resolve(ref("alias.json")) == {}


SCHEMA = {
    "type": "object",
    "properties": {
        "a": {"type": "object", "properties": {"b": {"type": "string"}}, "additionalProperties": False},
        "arr": {"type": "array", "items": {"type": "object"}},
        "ref": {"$ref": "#/x"},
        "one": {"oneOf": [{"type": "object"}]},
        "free": {"type": "object", "additionalProperties": {"type": "object", "properties": {"k": {}}}},
        "pat": {"type": "object", "patternProperties": {"^x": {}}},
    },
}


def test_lookup_found() -> None:
    assert lookup_path(SCHEMA, ()).status == LookupStatus.found
    assert lookup_path(SCHEMA, ("a", "b")).status == LookupStatus.found
    assert lookup_path(SCHEMA, ("free", "anything", "k")).status == LookupStatus.found


def test_lookup_missing_in_closed_schema() -> None:
    result = lookup_path(SCHEMA, ("a", "c"))

    assert result.status == LookupStatus.missing
    assert result.reason == MissingReason.closed_schema
    assert result.closed and result.at == 1


def test_lookup_missing_in_open_schema() -> None:
    result = lookup_path(SCHEMA, ("zzz",))

    assert result.status == LookupStatus.missing
    assert result.reason == MissingReason.open_schema
    assert not result.closed


def test_lookup_inside_a_scalar_has_its_own_reason() -> None:
    result = lookup_path(SCHEMA, ("a", "b", "deeper"))

    assert result.status == LookupStatus.missing
    assert result.reason == MissingReason.not_an_object
    assert result.closed and result.at == 2


@pytest.mark.parametrize("path", [("arr", "x"), ("ref", "x"), ("one", "x"), ("pat", "xyz")])
def test_lookup_is_unknown_when_static_analysis_cannot_decide(path: tuple[str, ...]) -> None:
    assert lookup_path(SCHEMA, path).status == LookupStatus.unknown


def test_lookup_boolean_schema_is_unknown() -> None:
    assert lookup_path({"properties": {"a": True}}, ("a", "b")).status == LookupStatus.unknown
