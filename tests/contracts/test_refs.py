from pydantic import BaseModel
import pytest

from agent_runtime.contracts.refs import (
    RefParseError,
    SourceKind,
    SourceRef,
    SourceRefField,
    format_source_ref,
    parse_source_ref,
)


class DummyRefContainer(BaseModel):
    ref: SourceRefField


def test_parse_valid_references() -> None:
    r1 = parse_source_ref("run.input")
    assert r1.kind == SourceKind.run_input
    assert r1.path == ()

    r2 = parse_source_ref("run.input.user.query")
    assert r2.kind == SourceKind.run_input
    assert r2.path == ("user", "query")

    r3 = parse_source_ref("nodes.task_1.output")
    assert r3.kind == SourceKind.node_output
    assert r3.node_id == "task_1"
    assert r3.path == ()

    r4 = parse_source_ref("nodes.task_1.output.result.summary")
    assert r4.kind == SourceKind.node_output
    assert r4.node_id == "task_1"
    assert r4.path == ("result", "summary")

    r5 = parse_source_ref("artifact:file_123")
    assert r5.kind == SourceKind.artifact
    assert r5.artifact_id == "file_123"
    assert r5.path == ()


@pytest.mark.parametrize(
    "invalid_raw",
    [
        "",
        "   ",
        "artifacts.file_123",        
        "artifact",                  
        "artifact_123",              
        "artifact:",                 
        "run.input with spaces",
        "nodes..output",
        "run..input",
        "nodes.task_1.output.",      
        "nodes.task_1.output.0",     
        "nodes.task_1.output.items.0",
        "unknown.source.output",
        "nodes.task_1.input",
        "run.output",
        "a" * 300,
    ],
)
def test_parse_invalid_references(invalid_raw: str) -> None:
    with pytest.raises(RefParseError):
        parse_source_ref(invalid_raw)


def test_format_source_ref() -> None:
    assert format_source_ref(SourceRef(kind=SourceKind.artifact, artifact_id="art-1")) == "artifact:art-1"
    assert format_source_ref(SourceRef(kind=SourceKind.run_input, path=("a", "b"))) == "run.input.a.b"
    assert format_source_ref(SourceRef(kind=SourceKind.run_input)) == "run.input"
    assert (
        format_source_ref(SourceRef(kind=SourceKind.node_output, node_id="step1", path=("out",)))
        == "nodes.step1.output.out"
    )