from collections.abc import Callable, Sequence
from functools import partial

from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.validation.issues import Issue, Severity, ValidationReport
from agent_runtime.validation.rules import (
    check_cycles,
    check_data_flow,
    check_references,
    check_routing,
    check_topology,
)
from agent_runtime.validation.schema_resolver import SchemaResolver

Rule = Callable[[PipelineSpec], list[Issue]]


def validate_pipeline(spec: PipelineSpec, resolver: SchemaResolver | None = None) -> ValidationReport:
    stages: Sequence[Sequence[Rule]] = (
        (check_references,),
        (check_topology, check_cycles),
        (check_routing, partial(check_data_flow, resolver=resolver)),
    )
    issues: list[Issue] = []
    for stage in stages:
        stage_issues: list[Issue] = []
        for rule in stage:
            stage_issues.extend(rule(spec))
        issues.extend(stage_issues)
        if any(issue.severity == Severity.error for issue in stage_issues):
            break
    return ValidationReport.from_issues(issues)
