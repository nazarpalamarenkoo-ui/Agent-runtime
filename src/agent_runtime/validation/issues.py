from collections.abc import Iterable
from enum import StrEnum
from typing import Self

from agent_runtime.contracts.base import StrictModel

PathItem = str | int
IssuePath = tuple[PathItem, ...]


class Severity(StrEnum):
    error = "error"
    warning = "warning"


class IssueCode(StrEnum):
    file_too_large = "file_too_large"
    file_unreadable = "file_unreadable"
    invalid_encoding = "invalid_encoding"
    invalid_json = "invalid_json"
    duplicate_json_key = "duplicate_json_key"
    root_not_object = "root_not_object"
    schema_version_missing = "schema_version_missing"
    schema_version_invalid = "schema_version_invalid"
    schema_version_too_new = "schema_version_too_new"
    schema_version_too_old = "schema_version_too_old"
    schema_error = "schema_error"

    unknown_node = "unknown_node"
    unknown_agent = "unknown_agent"
    unknown_llm_profile = "unknown_llm_profile"
    agent_without_llm_profile = "agent_without_llm_profile"
    unused_agent = "unused_agent"

    input_node_count = "input_node_count"
    no_output_node = "no_output_node"
    edge_into_input = "edge_into_input"
    edge_from_output = "edge_from_output"
    unreachable_from_input = "unreachable_from_input"
    cannot_reach_output = "cannot_reach_output"
    duplicate_edge = "duplicate_edge"

    undeclared_cycle = "undeclared_cycle"
    back_edge_not_closing_cycle = "back_edge_not_closing_cycle"

    condition_on_non_condition_node = "condition_on_non_condition_node"
    default_on_non_condition_node = "default_on_non_condition_node"
    condition_branch_without_predicate = "condition_branch_without_predicate"
    multiple_default_edges = "multiple_default_edges"
    missing_default_edge = "missing_default_edge"
    back_edge_not_from_condition = "back_edge_not_from_condition"
    parallel_too_few_branches = "parallel_too_few_branches"
    parallel_no_common_merge = "parallel_no_common_merge"
    merge_too_few_inputs = "merge_too_few_inputs"

    source_not_available = "source_not_available"
    source_is_routing_node = "source_is_routing_node"
    source_path_not_found = "source_path_not_found"
    source_path_maybe_missing = "source_path_maybe_missing"
    schema_file_not_found = "schema_file_not_found"
    schema_file_invalid = "schema_file_invalid"


class Issue(StrictModel):
    code: IssueCode
    severity: Severity
    path: IssuePath = ()
    message: str


def error(code: IssueCode, path: IssuePath, message: str) -> Issue:
    return Issue(code=code, severity=Severity.error, path=path, message=message)


def warning(code: IssueCode, path: IssuePath, message: str) -> Issue:
    return Issue(code=code, severity=Severity.warning, path=path, message=message)


def format_path(path: IssuePath) -> str:
    return "".join("/" + str(seg).replace("~", "~0").replace("/", "~1") for seg in path)


class ValidationReport(StrictModel):
    issues: tuple[Issue, ...] = ()

    @classmethod
    def from_issues(cls, issues: Iterable[Issue]) -> Self:
        return cls(issues=tuple(issues))

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == Severity.error)

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == Severity.warning)

    @property
    def ok(self) -> bool:
        return not self.errors

    def merged(self, other: Self) -> Self:
        return type(self)(issues=self.issues + other.issues)