from typing import Any

import pytest

from agent_runtime.validation.issues import IssueCode as C
from agent_runtime.validation.issues import Severity
from agent_runtime.validation.pipeline_validator import validate_pipeline
from tests.support.memory_resolver import InMemorySchemaResolver
from tests.support.validation_builder import (
    CLOSED_SCHEMA,
    OPEN_SCHEMA,
    WORK_SCHEMA_REF,
    agent_node,
    condition_pipeline_dict,
    edge,
    loop_pipeline_dict,
    mapping,
    predicate,
    to_spec,
)


def codes(report: Any) -> list[C]:
    return [i.code for i in report.issues]


def run(data: dict[str, Any], resolver: Any = None) -> Any:
    return validate_pipeline(to_spec(data), resolver)


def test_validation_is_deterministic(data: dict[str, Any]) -> None:
    data["edges"] += [edge("work", "ghost"), edge("ghost2", "out")]

    assert run(data) == run(data)


def test_later_stages_do_not_run_after_a_stage_with_errors(data: dict[str, Any]) -> None:
    data["edges"].append(edge("ghost", "out"))
    data["nodes"].append({"id": "island", "type": "output"})  # would be unreachable in stage 2

    assert codes(run(data)) == [C.unknown_node]


def test_warnings_do_not_stop_later_stages(data: dict[str, Any]) -> None:
    data["agents"].append({"id": "spare", "profile": "writer"})  # stage 1 warning
    data["edges"][0]["is_default"] = True  # stage 3 error

    assert codes(run(data)) == [C.unused_agent, C.default_on_non_condition_node]


def test_a_stage_reports_everything_it_finds(data: dict[str, Any]) -> None:
    data["nodes"][1]["agent_id"] = "nobody"
    data["default_llm_profile"] = "nope"
    data["edges"].append(edge("ghost", "out"))

    assert set(codes(run(data))) == {C.unknown_agent, C.unknown_llm_profile, C.unknown_node, C.unused_agent}


def test_independent_cycles_are_all_reported(data: dict[str, Any]) -> None:
    data["nodes"] = [{"id": "in", "type": "input"}, agent_node("a"), agent_node("b"),
                     agent_node("c"), agent_node("d"), {"id": "out", "type": "output"}]
    data["edges"] = [edge("in", "a"), edge("a", "b"), edge("b", "a"), edge("b", "c"),
                     edge("c", "d"), edge("d", "c"), edge("d", "out")]

    report = run(data)

    cycle_issues = [i for i in report.issues if i.code == C.undeclared_cycle]
    assert len(cycle_issues) == 2
    assert "a -> b -> a" in cycle_issues[0].message


def test_declared_back_edge_loop_is_valid() -> None:
    assert run(loop_pipeline_dict()).issues == ()


def test_run_input_is_checked_against_the_input_node_schema(data: dict[str, Any]) -> None:
    data["nodes"][0]["output_schema"] = {"$ref": "schemas/in.json"}
    data["edges"][1]["input_mapping"] = mapping("run.input.zzz")
    resolver = InMemorySchemaResolver({WORK_SCHEMA_REF: OPEN_SCHEMA, "schemas/in.json": CLOSED_SCHEMA})

    assert codes(run(data, resolver)) == [C.source_path_not_found]


def test_run_input_without_input_schema_is_not_checked(data: dict[str, Any], resolver: Any) -> None:
    data["edges"][1]["input_mapping"] = mapping("run.input.anything.at.all")

    assert run(data, resolver).issues == ()


def test_sources_must_come_from_the_edge_source_or_its_ancestors(data: dict[str, Any]) -> None:
    data["nodes"].insert(2, agent_node("other"))
    data["edges"] = [edge("in", "work"), edge("in", "other"),
                     edge("work", "out", input_mapping=mapping("nodes.other.output.title")),
                     edge("other", "out")]

    assert codes(run(data)) == [C.source_not_available]


def test_source_may_be_a_loop_body_ancestor_on_a_back_edge() -> None:
    data = loop_pipeline_dict()
    data["edges"][3]["input_mapping"] = mapping("nodes.work.output.title")

    assert run(data, InMemorySchemaResolver({WORK_SCHEMA_REF: CLOSED_SCHEMA})).issues == ()


def test_artifact_sources_are_not_checked(data: dict[str, Any], resolver: Any) -> None:
    data["edges"][1]["input_mapping"] = mapping("artifact:some_artifact")

    assert run(data, resolver).issues == ()


def test_predicate_field_is_checked_like_a_mapping() -> None:
    data = condition_pipeline_dict()
    data["edges"][1]["condition"] = predicate("nodes.work.output.x")  # work is downstream of c

    assert codes(run(data)) == [C.source_not_available]


@pytest.mark.parametrize("schema_fragment", [
    {"type": "object", "properties": {"a": {"oneOf": [{"type": "object"}]}, "title": {"type": "string"}}},
    {"type": "object", "properties": {"a": {"type": "array"}, "title": {}}},
    {"type": "object", "properties": {"a": {"$ref": "#/defs/x"}, "title": {}}},
])
@pytest.mark.parametrize("source", ["nodes.work.output.title", "nodes.work.output.a.deep.er"])
def test_found_and_statically_unknown_paths_are_silent(
    data: dict[str, Any], schema_fragment: dict[str, Any], source: str
) -> None:
    data["edges"][1]["input_mapping"] = mapping(source)

    assert run(data, InMemorySchemaResolver({WORK_SCHEMA_REF: schema_fragment})).issues == ()


def test_descending_into_a_scalar_field_is_an_error_with_its_own_message(data: dict[str, Any]) -> None:
    data["edges"][1]["input_mapping"] = mapping("nodes.work.output.title.sub")

    report = run(data, InMemorySchemaResolver({WORK_SCHEMA_REF: OPEN_SCHEMA}))

    assert codes(report) == [C.source_path_not_found]
    assert "is not an object" in report.issues[0].message
    assert "additionalProperties" not in report.issues[0].message


def test_without_a_resolver_schema_checks_are_skipped(data: dict[str, Any]) -> None:
    data["edges"][1]["input_mapping"] = mapping("nodes.work.output.nope")

    assert run(data).issues == ()


def test_a_missing_schema_file_is_reported_once_even_if_many_nodes_share_it(data: dict[str, Any]) -> None:
    data["nodes"].insert(2, agent_node("work2"))
    data["edges"] = [edge("in", "work"), edge("work", "work2"), edge("work2", "out")]

    report = run(data, InMemorySchemaResolver({}))

    # One issue per schema file, attached to the first node that uses it.
    assert [i.code for i in report.issues] == [C.schema_file_not_found]
    assert report.issues[0].path == ("nodes", 1, "output_schema", "$ref")


def test_edges_with_different_conditions_are_not_duplicates() -> None:
    data = condition_pipeline_dict()
    data["edges"].append(edge("c", "work", condition=predicate(op="exists", field="run.input.y")))

    assert C.duplicate_edge not in codes(run(data))


def test_severity_of_duplicate_edge_is_a_warning(data: dict[str, Any]) -> None:
    data["edges"].append(edge("work", "out"))

    report = run(data)

    assert report.ok
    assert [i.severity for i in report.issues] == [Severity.warning]
