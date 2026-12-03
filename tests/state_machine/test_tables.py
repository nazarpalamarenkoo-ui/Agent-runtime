from collections import deque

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
    NODE_ACTIVE,
    NODE_INITIAL,
    NODE_TERMINAL,
    NODE_TRANSITIONS,
    RUN_ACTIVE,
    RUN_INITIAL,
    RUN_TERMINAL,
    RUN_TRANSITIONS,
    next_node_status,
    next_run_status,
)

EXPECTED_NODE_TRANSITIONS: dict[tuple[NodeStatus, NodeTrigger], NodeStatus] = {
    (NodeStatus.pending, NodeTrigger.dependencies_satisfied): NodeStatus.ready,
    (NodeStatus.pending, NodeTrigger.branch_not_selected): NodeStatus.skipped,
    (NodeStatus.pending, NodeTrigger.predecessor_skipped): NodeStatus.skipped,
    (NodeStatus.pending, NodeTrigger.cancel_requested): NodeStatus.cancelled,

    (NodeStatus.ready, NodeTrigger.started): NodeStatus.running,
    (NodeStatus.ready, NodeTrigger.fatal_error): NodeStatus.failed,
    (NodeStatus.ready, NodeTrigger.cancel_requested): NodeStatus.cancelled,

    (NodeStatus.running, NodeTrigger.succeeded): NodeStatus.succeeded,
    (NodeStatus.running, NodeTrigger.retryable_error): NodeStatus.retry_wait,
    (NodeStatus.running, NodeTrigger.fatal_error): NodeStatus.failed,
    (NodeStatus.running, NodeTrigger.approval_requested): NodeStatus.waiting_for_approval,
    (NodeStatus.running, NodeTrigger.auth_blocked): NodeStatus.ready,
    (NodeStatus.running, NodeTrigger.crash_no_intent): NodeStatus.recovering,
    (NodeStatus.running, NodeTrigger.crash_with_intent): NodeStatus.indeterminate,
    (NodeStatus.running, NodeTrigger.outcome_unknown): NodeStatus.indeterminate,
    (NodeStatus.running, NodeTrigger.cancel_requested): NodeStatus.cancelled,

    (NodeStatus.waiting_for_approval, NodeTrigger.approved): NodeStatus.running,
    (NodeStatus.waiting_for_approval, NodeTrigger.rejected): NodeStatus.failed,
    (NodeStatus.waiting_for_approval, NodeTrigger.cancel_requested): NodeStatus.cancelled,

    (NodeStatus.retry_wait, NodeTrigger.retry_wait_elapsed): NodeStatus.ready,
    (NodeStatus.retry_wait, NodeTrigger.cancel_requested): NodeStatus.cancelled,

    (NodeStatus.recovering, NodeTrigger.recovery_resolved): NodeStatus.ready,
    (NodeStatus.recovering, NodeTrigger.fatal_error): NodeStatus.failed,
    (NodeStatus.recovering, NodeTrigger.cancel_requested): NodeStatus.cancelled,

    (NodeStatus.indeterminate, NodeTrigger.resolve_retry): NodeStatus.ready,
    (NodeStatus.indeterminate, NodeTrigger.resolve_skip): NodeStatus.skipped,
    (NodeStatus.indeterminate, NodeTrigger.resolve_completed): NodeStatus.succeeded,
    (NodeStatus.indeterminate, NodeTrigger.cancel_requested): NodeStatus.cancelled,
}

EXPECTED_RUN_TRANSITIONS: dict[tuple[RunStatus, RunTrigger], RunStatus] = {
    (RunStatus.created, RunTrigger.started): RunStatus.running,
    (RunStatus.created, RunTrigger.fatal_error): RunStatus.failed,
    (RunStatus.created, RunTrigger.cancel_requested): RunStatus.cancelled,

    (RunStatus.running, RunTrigger.succeeded): RunStatus.succeeded,
    (RunStatus.running, RunTrigger.auth_required): RunStatus.paused_auth,
    (RunStatus.running, RunTrigger.approval_requested): RunStatus.waiting_for_approval,
    (RunStatus.running, RunTrigger.crash_detected): RunStatus.recovering,
    (RunStatus.running, RunTrigger.fatal_error): RunStatus.failed,
    (RunStatus.running, RunTrigger.cancel_requested): RunStatus.cancelled,

    (RunStatus.paused_auth, RunTrigger.auth_resolved): RunStatus.running,
    (RunStatus.paused_auth, RunTrigger.fatal_error): RunStatus.failed,
    (RunStatus.paused_auth, RunTrigger.cancel_requested): RunStatus.cancelled,

    (RunStatus.waiting_for_approval, RunTrigger.approved): RunStatus.running,
    (RunStatus.waiting_for_approval, RunTrigger.rejected): RunStatus.failed,
    (RunStatus.waiting_for_approval, RunTrigger.fatal_error): RunStatus.failed,
    (RunStatus.waiting_for_approval, RunTrigger.cancel_requested): RunStatus.cancelled,

    (RunStatus.recovering, RunTrigger.recovery_resolved): RunStatus.running,
    (RunStatus.recovering, RunTrigger.approval_requested): RunStatus.waiting_for_approval,
    (RunStatus.recovering, RunTrigger.fatal_error): RunStatus.failed,
    (RunStatus.recovering, RunTrigger.cancel_requested): RunStatus.cancelled,
}


def test_transition_matrix_sizes() -> None:
    # 28 transitions for nodes (+1 for outcome_unknown)
    assert len(NODE_TRANSITIONS.transitions) == 28
    assert len(RUN_TRANSITIONS.transitions) == 20
    assert len(NODE_ACTIVE) == 7
    assert len(RUN_ACTIVE) == 5
    assert NODE_INITIAL == NodeStatus.pending
    assert RUN_INITIAL == RunStatus.created


@pytest.mark.parametrize("status", list(NodeStatus))
@pytest.mark.parametrize("trigger", list(NodeTrigger))
def test_node_full_matrix_exhaustive(status: NodeStatus, trigger: NodeTrigger) -> None:
    pair = (status, trigger)
    if pair in EXPECTED_NODE_TRANSITIONS:
        expected = EXPECTED_NODE_TRANSITIONS[pair]
        assert NODE_TRANSITIONS.can(status, trigger) is True
        assert NODE_TRANSITIONS.apply(status, trigger) == expected
        assert next_node_status(status, trigger) == expected
    else:
        assert NODE_TRANSITIONS.can(status, trigger) is False
        with pytest.raises(InvalidTransition):
            NODE_TRANSITIONS.apply(status, trigger)
        with pytest.raises(InvalidTransition):
            next_node_status(status, trigger)


@pytest.mark.parametrize("status", list(RunStatus))
@pytest.mark.parametrize("trigger", list(RunTrigger))
def test_run_full_matrix_exhaustive(status: RunStatus, trigger: RunTrigger) -> None:
    pair = (status, trigger)
    if pair in EXPECTED_RUN_TRANSITIONS:
        expected = EXPECTED_RUN_TRANSITIONS[pair]
        assert RUN_TRANSITIONS.can(status, trigger) is True
        assert RUN_TRANSITIONS.apply(status, trigger) == expected
        assert next_run_status(status, trigger) == expected
    else:
        assert RUN_TRANSITIONS.can(status, trigger) is False
        with pytest.raises(InvalidTransition):
            RUN_TRANSITIONS.apply(status, trigger)
        with pytest.raises(InvalidTransition):
            next_run_status(status, trigger)


def test_terminals_bidirectional_synchronization() -> None:
    for term in TERMINAL_NODE_STATUSES:
        assert NODE_TRANSITIONS.allowed(term) == frozenset()
    for s in NodeStatus:
        if len(NODE_TRANSITIONS.allowed(s)) == 0:
            assert s in TERMINAL_NODE_STATUSES

    for term in TERMINAL_RUN_STATUSES:
        assert RUN_TRANSITIONS.allowed(term) == frozenset()
    for r in RunStatus:
        if len(RUN_TRANSITIONS.allowed(r)) == 0:
            assert r in TERMINAL_RUN_STATUSES


def test_bfs_reachability() -> None:
    visited_nodes: set[NodeStatus] = set()
    q_nodes = deque([NODE_INITIAL])
    visited_nodes.add(NODE_INITIAL)

    while q_nodes:
        curr = q_nodes.popleft()
        for trg in NODE_TRANSITIONS.allowed(curr):
            nxt = NODE_TRANSITIONS.apply(curr, trg)
            if nxt not in visited_nodes:
                visited_nodes.add(nxt)
                q_nodes.append(nxt)

    assert visited_nodes == set(NodeStatus)

    visited_runs: set[RunStatus] = set()
    q_runs = deque([RUN_INITIAL])
    visited_runs.add(RUN_INITIAL)

    while q_runs:
        curr_r = q_runs.popleft()
        for trg_r in RUN_TRANSITIONS.allowed(curr_r):
            nxt_r = RUN_TRANSITIONS.apply(curr_r, trg_r)
            if nxt_r not in visited_runs:
                visited_runs.add(nxt_r)
                q_runs.append(nxt_r)

    assert visited_runs == set(RunStatus)


def test_no_traps_non_terminals_can_reach_terminal() -> None:
    for node_state in NODE_ACTIVE:
        visited: set[NodeStatus] = {node_state}
        q: deque[NodeStatus] = deque([node_state])
        reached_terminal = False

        while q and not reached_terminal:
            curr = q.popleft()
            if curr in NODE_TERMINAL:
                reached_terminal = True
                break
            for trg in NODE_TRANSITIONS.allowed(curr):
                nxt = NODE_TRANSITIONS.apply(curr, trg)
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)

        assert reached_terminal, f"Node state {node_state} is a trap"

    for run_state in RUN_ACTIVE:
        visited_r: set[RunStatus] = {run_state}
        q_r: deque[RunStatus] = deque([run_state])
        reached_terminal_r = False

        while q_r and not reached_terminal_r:
            curr_r = q_r.popleft()
            if curr_r in RUN_TERMINAL:
                reached_terminal_r = True
                break
            for trg_r in RUN_TRANSITIONS.allowed(curr_r):
                nxt_r = RUN_TRANSITIONS.apply(curr_r, trg_r)
                if nxt_r not in visited_r:
                    visited_r.add(nxt_r)
                    q_r.append(nxt_r)

        assert reached_terminal_r, f"Run state {run_state} is a trap"


def test_no_dead_triggers() -> None:
    used_node_triggers = {trg for (_, trg) in NODE_TRANSITIONS.transitions.keys()}
    assert used_node_triggers == set(NodeTrigger)

    used_run_triggers = {trg for (_, trg) in RUN_TRANSITIONS.transitions.keys()}
    assert used_run_triggers == set(RunTrigger)


def test_cancel_requested_properties() -> None:
    assert {s for s in NodeStatus if NodeTrigger.cancel_requested in NODE_TRANSITIONS.allowed(s)} == NODE_ACTIVE
    for s in NODE_ACTIVE:
        assert next_node_status(s, NodeTrigger.cancel_requested) == NodeStatus.cancelled

    assert {r for r in RunStatus if RunTrigger.cancel_requested in RUN_TRANSITIONS.allowed(r)} == RUN_ACTIVE
    for r in RUN_ACTIVE:
        assert next_run_status(r, RunTrigger.cancel_requested) == RunStatus.cancelled