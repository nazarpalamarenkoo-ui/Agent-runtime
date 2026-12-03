import pytest

from agent_runtime.contracts.states import (
    TERMINAL_NODE_STATUSES,
    TERMINAL_RUN_STATUSES,
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
)
from agent_runtime.state_machine.errors import InvalidTransition
from agent_runtime.state_machine.tables import (
    NODE_TRANSITIONS,
    RUN_TRANSITIONS,
    next_node_status,
    next_run_status,
)


def _run_node_chain(start: NodeStatus, triggers: list[NodeTrigger]) -> NodeStatus:
    curr = start
    for trg in triggers:
        curr = next_node_status(curr, trg)
    return curr


def _run_run_chain(start: RunStatus, triggers: list[RunTrigger]) -> RunStatus:
    curr = start
    for trg in triggers:
        curr = next_run_status(curr, trg)
    return curr


def test_scenario_happy_path() -> None:
    final = _run_node_chain(
        NodeStatus.pending,
        [
            NodeTrigger.dependencies_satisfied,
            NodeTrigger.started,
            NodeTrigger.succeeded,
        ],
    )
    assert final == NodeStatus.succeeded


def test_scenario_retry() -> None:
    final = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.retryable_error,
            NodeTrigger.retry_wait_elapsed,
            NodeTrigger.started,
            NodeTrigger.succeeded,
        ],
    )
    assert final == NodeStatus.succeeded


def test_scenario_approval_and_reject() -> None:
    approved = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.approval_requested,
            NodeTrigger.approved,
            NodeTrigger.succeeded,
        ],
    )
    assert approved == NodeStatus.succeeded

    rejected = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.approval_requested,
            NodeTrigger.rejected,
        ],
    )
    assert rejected == NodeStatus.failed


def test_scenario_auth() -> None:
    final = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.auth_blocked,
            NodeTrigger.started,
            NodeTrigger.succeeded,
        ],
    )
    assert final == NodeStatus.succeeded


def test_scenario_crash_without_and_with_intent() -> None:
    no_intent = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.crash_no_intent,
            NodeTrigger.recovery_resolved,
            NodeTrigger.started,
            NodeTrigger.succeeded,
        ],
    )
    assert no_intent == NodeStatus.succeeded

    indet = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.crash_with_intent,
        ],
    )
    assert indet == NodeStatus.indeterminate

    # Resolution triggers
    assert next_node_status(indet, NodeTrigger.resolve_retry) == NodeStatus.ready
    assert next_node_status(indet, NodeTrigger.resolve_skip) == NodeStatus.skipped
    assert next_node_status(indet, NodeTrigger.resolve_completed) == NodeStatus.succeeded


def test_scenario_outcome_unknown_timeout() -> None:
    """A call with an open intent timed out (outcome unknown), leading to indeterminate."""
    indet = _run_node_chain(
        NodeStatus.ready,
        [
            NodeTrigger.started,
            NodeTrigger.outcome_unknown,
        ],
    )
    assert indet == NodeStatus.indeterminate
    assert next_node_status(indet, NodeTrigger.resolve_retry) == NodeStatus.ready


def test_scenario_skip_transitions() -> None:
    assert next_node_status(NodeStatus.pending, NodeTrigger.branch_not_selected) == NodeStatus.skipped
    assert next_node_status(NodeStatus.pending, NodeTrigger.predecessor_skipped) == NodeStatus.skipped


def test_scenario_run_lifecycles() -> None:
    res1 = _run_run_chain(
        RunStatus.created,
        [
            RunTrigger.started,
            RunTrigger.auth_required,
            RunTrigger.auth_resolved,
            RunTrigger.succeeded,
        ],
    )
    assert res1 == RunStatus.succeeded

    res2 = _run_run_chain(
        RunStatus.created,
        [
            RunTrigger.started,
            RunTrigger.crash_detected,
            RunTrigger.approval_requested,
            RunTrigger.approved,
            RunTrigger.succeeded,
        ],
    )
    assert res2 == RunStatus.succeeded


@pytest.mark.parametrize("term_state", list(TERMINAL_NODE_STATUSES))
@pytest.mark.parametrize("trg", list(NodeTrigger))
def test_node_forbidden_after_terminal(term_state: NodeStatus, trg: NodeTrigger) -> None:
    assert NODE_TRANSITIONS.can(term_state, trg) is False
    with pytest.raises(InvalidTransition):
        NODE_TRANSITIONS.apply(term_state, trg)


@pytest.mark.parametrize("term_state", list(TERMINAL_RUN_STATUSES))
@pytest.mark.parametrize("trg", list(RunTrigger))
def test_run_forbidden_after_terminal(term_state: RunStatus, trg: RunTrigger) -> None:
    assert RUN_TRANSITIONS.can(term_state, trg) is False
    with pytest.raises(InvalidTransition):
        RUN_TRANSITIONS.apply(term_state, trg)