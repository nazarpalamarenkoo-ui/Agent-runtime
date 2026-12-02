import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agent_runtime.validation.issues import IssueCode as C
from agent_runtime.validation.issues import IssuePath, Severity, ValidationReport
from agent_runtime.validation.loader import load_pipeline_data, load_pipeline_file, load_pipeline_text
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
    parallel_pipeline_dict,
    predicate,
    to_spec,
    valid_pipeline_dict,
)

Case = Callable[[Path], ValidationReport]

CASES: dict[C, tuple[Case, IssuePath]] = {}
WARNING_CODES = {C.unused_agent, C.duplicate_edge, C.missing_default_edge, C.source_path_maybe_missing}


def case(code: C, path: IssuePath) -> Callable[[Case], Case]:
    def register(fn: Case) -> Case:
        CASES[code] = (fn, path)
        return fn

    return register


def validate(data: dict[str, Any], schema: dict[str, Any] | None = None) -> ValidationReport:
    resolver = InMemorySchemaResolver({WORK_SCHEMA_REF: schema if schema is not None else OPEN_SCHEMA})
    return validate_pipeline(to_spec(data), resolver)


@case(C.file_too_large, ())
def case_file_too_large(tmp_path: Path) -> ValidationReport:
    file = tmp_path / "p.json"
    file.write_text(json.dumps(valid_pipeline_dict()), encoding="utf-8")
    return load_pipeline_file(file, max_bytes=10).report


@case(C.file_unreadable, ())
def case_file_unreadable(tmp_path: Path) -> ValidationReport:
    return load_pipeline_file(tmp_path / "missing.json").report


@case(C.invalid_encoding, ())
def case_invalid_encoding(tmp_path: Path) -> ValidationReport:
    file = tmp_path / "p.json"
    file.write_bytes(b"\xff\xfe\x00 not utf-8")
    return load_pipeline_file(file).report


@case(C.invalid_json, ())
def case_invalid_json(_: Path) -> ValidationReport:
    return load_pipeline_text("{oops", resolver=None).report


@case(C.duplicate_json_key, ())
def case_duplicate_json_key(_: Path) -> ValidationReport:
    return load_pipeline_text('{"a": 1, "a": 2}', resolver=None).report


@case(C.root_not_object, ())
def case_root_not_object(_: Path) -> ValidationReport:
    return load_pipeline_text("[1, 2]", resolver=None).report


@case(C.schema_version_missing, ("schema_version",))
def case_schema_version_missing(_: Path) -> ValidationReport:
    return load_pipeline_data({}, resolver=None).report


@case(C.schema_version_invalid, ("schema_version",))
def case_schema_version_invalid(_: Path) -> ValidationReport:
    return load_pipeline_data({"schema_version": True}, resolver=None).report


@case(C.schema_version_too_new, ("schema_version",))
def case_schema_version_too_new(_: Path) -> ValidationReport:
    return load_pipeline_data({"schema_version": 2}, resolver=None).report


@case(C.schema_version_too_old, ("schema_version",))
def case_schema_version_too_old(_: Path) -> ValidationReport:
    return load_pipeline_data({"schema_version": 0}, resolver=None).report


@case(C.schema_error, ("nodes", 1, "agent", "agent_id"))
def case_schema_error(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"][1]["agent_id"] = "not a valid id"
    return load_pipeline_data(data, resolver=None).report


@case(C.unknown_node, ("edges", 2, "to"))
def case_unknown_node(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"].append(edge("work", "ghost"))
    return validate(data)


@case(C.unknown_agent, ("nodes", 1, "agent_id"))
def case_unknown_agent(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"][1]["agent_id"] = "nobody"
    data["nodes"].append(agent_node("spare"))
    return validate(data)


@case(C.unknown_llm_profile, ("default_llm_profile",))
def case_unknown_llm_profile(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["default_llm_profile"] = "nope"
    return validate(data)


@case(C.agent_without_llm_profile, ("agents", 0))
def case_agent_without_llm_profile(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["default_llm_profile"] = None
    return validate(data)


@case(C.unused_agent, ("agents", 1))
def case_unused_agent(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["agents"].append({"id": "a2", "profile": "writer"})
    return validate(data)


@case(C.input_node_count, ("nodes",))
def case_input_node_count(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].append({"id": "in2", "type": "input"})
    data["edges"].append(edge("in2", "work"))
    return validate(data)


@case(C.no_output_node, ("nodes",))
def case_no_output_node(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].pop()
    data["edges"].pop()
    return validate(data)


@case(C.edge_into_input, ("edges", 3, "to"))
def case_edge_into_input(_: Path) -> ValidationReport:
    return validate(loop_pipeline_dict(back_target="in"))


@case(C.edge_from_output, ("edges", 2, "from"))
def case_edge_from_output(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].append({"id": "out2", "type": "output"})
    data["edges"].append(edge("out", "out2"))
    return validate(data)


@case(C.unreachable_from_input, ("nodes", 3))
def case_unreachable_from_input(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].append(agent_node("island"))
    data["edges"].append(edge("island", "out"))
    return validate(data)


@case(C.cannot_reach_output, ("nodes", 3))
def case_cannot_reach_output(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].append(agent_node("dead_end"))
    data["edges"].append(edge("work", "dead_end"))
    return validate(data)


@case(C.duplicate_edge, ("edges", 2))
def case_duplicate_edge(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"].append(edge("in", "work"))
    return validate(data)


@case(C.undeclared_cycle, ("edges", 3))
def case_undeclared_cycle(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].insert(2, agent_node("w2"))
    data["edges"] += [edge("work", "w2"), edge("w2", "work")]
    return validate(data)


@case(C.back_edge_not_closing_cycle, ("edges", 1, "back_edge"))
def case_back_edge_not_closing_cycle(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"][1]["back_edge"] = {"max_traversals": 2}
    return validate(data)


@case(C.condition_on_non_condition_node, ("edges", 0, "condition"))
def case_condition_on_non_condition_node(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"][0]["condition"] = predicate()
    return validate(data)


@case(C.default_on_non_condition_node, ("edges", 0, "is_default"))
def case_default_on_non_condition_node(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"][0]["is_default"] = True
    return validate(data)


@case(C.condition_branch_without_predicate, ("edges", 1))
def case_condition_branch_without_predicate(_: Path) -> ValidationReport:
    data = condition_pipeline_dict()
    del data["edges"][1]["condition"]
    return validate(data)


@case(C.multiple_default_edges, ("edges", 3, "is_default"))
def case_multiple_default_edges(_: Path) -> ValidationReport:
    data = condition_pipeline_dict()
    data["edges"][1] = edge("c", "work", is_default=True)
    return validate(data)


@case(C.missing_default_edge, ("nodes", 1))
def case_missing_default_edge(_: Path) -> ValidationReport:
    data = condition_pipeline_dict()
    data["edges"][3] = edge("c", "out", condition=predicate(op="exists"))
    return validate(data)


@case(C.back_edge_not_from_condition, ("edges", 3, "back_edge"))
def case_back_edge_not_from_condition(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].insert(2, agent_node("w2"))
    data["edges"] = [
        edge("in", "work"),
        edge("work", "w2"),
        edge("w2", "out"),
        edge("w2", "work", back_edge={"max_traversals": 2}),
    ]
    return validate(data)


@case(C.parallel_too_few_branches, ("nodes", 1))
def case_parallel_too_few_branches(_: Path) -> ValidationReport:
    data = parallel_pipeline_dict()
    data["nodes"] = [n for n in data["nodes"] if n["id"] != "w2"]
    data["edges"] = [edge("in", "p"), edge("p", "w1"), edge("w1", "m"), edge("in", "m"), edge("m", "out")]
    return validate(data)


@case(C.parallel_no_common_merge, ("nodes", 1))
def case_parallel_no_common_merge(_: Path) -> ValidationReport:
    data = parallel_pipeline_dict()
    data["nodes"] = [
        {"id": "in", "type": "input"},
        {"id": "p", "type": "parallel"},
        agent_node("w1"),
        agent_node("w2"),
        {"id": "out", "type": "output"},
        {"id": "out2", "type": "output"},
    ]
    data["edges"] = [
        edge("in", "p"),
        edge("p", "w1"),
        edge("p", "w2"),
        edge("w1", "out"),
        edge("w2", "out2"),
    ]
    return validate(data)


@case(C.merge_too_few_inputs, ("nodes", 2))
def case_merge_too_few_inputs(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["nodes"].insert(2, {"id": "m", "type": "merge", "strategy": "all"})
    data["edges"] = [edge("in", "work"), edge("work", "m"), edge("m", "out")]
    return validate(data)


SOURCE_PATH = ("edges", 1, "input_mapping", 0, "from")


@case(C.source_not_available, SOURCE_PATH)
def case_source_not_available(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"][1]["input_mapping"] = mapping("nodes.ghost.output")
    return validate(data)


@case(C.source_is_routing_node, ("edges", 2, "input_mapping", 0, "from"))
def case_source_is_routing_node(_: Path) -> ValidationReport:
    data = condition_pipeline_dict()
    data["edges"][2]["input_mapping"] = mapping("nodes.c.output")
    return validate(data)


@case(C.source_path_not_found, SOURCE_PATH)
def case_source_path_not_found(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"][1]["input_mapping"] = mapping("nodes.work.output.nope")
    return validate(data, CLOSED_SCHEMA)


@case(C.source_path_maybe_missing, SOURCE_PATH)
def case_source_path_maybe_missing(_: Path) -> ValidationReport:
    data = valid_pipeline_dict()
    data["edges"][1]["input_mapping"] = mapping("nodes.work.output.nope")
    return validate(data, OPEN_SCHEMA)


@case(C.schema_file_not_found, ("nodes", 1, "output_schema", "$ref"))
def case_schema_file_not_found(_: Path) -> ValidationReport:
    return validate_pipeline(to_spec(valid_pipeline_dict()), InMemorySchemaResolver({}))


@case(C.schema_file_invalid, ("nodes", 1, "output_schema", "$ref"))
def case_schema_file_invalid(_: Path) -> ValidationReport:
    return validate(valid_pipeline_dict(), {"type": 5})


@pytest.mark.parametrize("code", list(C), ids=lambda c: c.value)
def test_code_is_produced_alone_at_expected_path(code: C, tmp_path: Path) -> None:
    assert code in CASES, f"no test case registered for IssueCode.{code.name}"
    run_case, expected_path = CASES[code]

    report = run_case(tmp_path)

    assert [issue.code for issue in report.issues] == [code]
    assert report.issues[0].path == expected_path
    expected_severity = Severity.warning if code in WARNING_CODES else Severity.error
    assert report.issues[0].severity == expected_severity


def test_base_documents_are_clean() -> None:
    for builder in (valid_pipeline_dict, condition_pipeline_dict, loop_pipeline_dict, parallel_pipeline_dict):
        assert validate(builder()).issues == (), builder.__name__