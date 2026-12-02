from agent_runtime.validation.issues import (
    Issue,
    IssueCode,
    Severity,
    ValidationReport,
    format_path,
)


def make(code: IssueCode, severity: Severity) -> Issue:
    return Issue(code=code, severity=severity, path=("edges", 0), message="m")


def test_format_path() -> None:
    assert format_path(("edges", 1, "to")) == "/edges/1/to"
    assert format_path(("a/b", "c~d")) == "/a~1b/c~0d"
    assert format_path(()) == ""


def test_report_properties() -> None:
    err = make(IssueCode.unknown_node, Severity.error)
    warn = make(IssueCode.unused_agent, Severity.warning)

    assert ValidationReport(issues=(warn,)).ok
    report = ValidationReport(issues=(err, warn))
    assert not report.ok
    assert report.errors == (err,)
    assert report.warnings == (warn,)


def test_merge_keeps_order() -> None:
    a = ValidationReport(issues=(make(IssueCode.unknown_node, Severity.error),))
    b = ValidationReport(issues=(make(IssueCode.unused_agent, Severity.warning),))

    assert [i.code for i in a.merged(b).issues] == [IssueCode.unknown_node, IssueCode.unused_agent]


def test_codes_are_unique_lowercase_snake_case() -> None:
    values = [code.value for code in IssueCode]

    assert len(values) == len(set(values))
    assert all(v == v.lower() and " " not in v for v in values)
    assert all(code.value == code.name for code in IssueCode)


def test_issue_code_snapshot() -> None:
    expected_codes = {
        "file_too_large",
        "file_unreadable",
        "invalid_encoding",
        "invalid_json",
        "duplicate_json_key",
        "root_not_object",
        "schema_version_missing",
        "schema_version_invalid",
        "schema_version_too_new",
        "schema_version_too_old",
        "schema_error",
        "unknown_node",
        "unknown_agent",
        "unknown_llm_profile",
        "agent_without_llm_profile",
        "unused_agent",
        "input_node_count",
        "no_output_node",
        "edge_into_input",
        "edge_from_output",
        "unreachable_from_input",
        "cannot_reach_output",
        "duplicate_edge",
        "undeclared_cycle",
        "back_edge_not_closing_cycle",
        "condition_on_non_condition_node",
        "default_on_non_condition_node",
        "condition_branch_without_predicate",
        "multiple_default_edges",
        "missing_default_edge",
        "back_edge_not_from_condition",
        "parallel_too_few_branches",
        "parallel_no_common_merge",
        "merge_too_few_inputs",
        "source_not_available",
        "source_is_routing_node",
        "source_path_not_found",
        "source_path_maybe_missing",
        "schema_file_not_found",
        "schema_file_invalid",
    }
    assert {code.value for code in IssueCode} == expected_codes


def test_path_mixes_str_and_int_without_sorting_problems() -> None:
    issue_num = Issue(code=IssueCode.unknown_node, severity=Severity.error, path=("edges", 1, "to"), message="m1")
    issue_str = Issue(code=IssueCode.unknown_node, severity=Severity.error, path=("edges", "default"), message="m2")
    ordered = sorted([issue_str, issue_num], key=lambda item: format_path(item.path))
    assert ordered == [issue_num, issue_str]
    assert format_path(ordered[0].path) == "/edges/1/to"
    assert format_path(ordered[1].path) == "/edges/default"