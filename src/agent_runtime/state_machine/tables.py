from agent_runtime.contracts.states import (
    TERMINAL_NODE_STATUSES,
    TERMINAL_RUN_STATUSES,
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
)
from agent_runtime.state_machine.table import TransitionTable, rule

NODE_TERMINAL: frozenset[NodeStatus] = TERMINAL_NODE_STATUSES
RUN_TERMINAL: frozenset[RunStatus] = TERMINAL_RUN_STATUSES

NODE_ACTIVE: frozenset[NodeStatus] = frozenset(NodeStatus) - NODE_TERMINAL
RUN_ACTIVE: frozenset[RunStatus] = frozenset(RunStatus) - RUN_TERMINAL

NODE_TRANSITIONS: TransitionTable[NodeStatus, NodeTrigger] = TransitionTable(
    name="node",
    states=NodeStatus,
    triggers=NodeTrigger,
    initial=NodeStatus.pending,
    terminal=NODE_TERMINAL,
    rules=[
        rule(NodeStatus.pending, NodeTrigger.dependencies_satisfied, NodeStatus.ready),
        rule(NodeStatus.pending, NodeTrigger.branch_not_selected, NodeStatus.skipped),
        rule(NodeStatus.pending, NodeTrigger.predecessor_skipped, NodeStatus.skipped),

        rule(NodeStatus.ready, NodeTrigger.started, NodeStatus.running),
        rule(NodeStatus.ready, NodeTrigger.fatal_error, NodeStatus.failed),

        rule(NodeStatus.running, NodeTrigger.succeeded, NodeStatus.succeeded),
        rule(NodeStatus.running, NodeTrigger.retryable_error, NodeStatus.retry_wait),
        rule(NodeStatus.running, NodeTrigger.fatal_error, NodeStatus.failed),
        rule(NodeStatus.running, NodeTrigger.approval_requested, NodeStatus.waiting_for_approval),
        rule(NodeStatus.running, NodeTrigger.auth_blocked, NodeStatus.ready),
        rule(NodeStatus.running, NodeTrigger.crash_no_intent, NodeStatus.recovering),
        rule(NodeStatus.running, NodeTrigger.crash_with_intent, NodeStatus.indeterminate),
        rule(NodeStatus.running, NodeTrigger.outcome_unknown, NodeStatus.indeterminate),

        rule(NodeStatus.waiting_for_approval, NodeTrigger.approved, NodeStatus.running),
        rule(NodeStatus.waiting_for_approval, NodeTrigger.rejected, NodeStatus.failed),

        rule(NodeStatus.retry_wait, NodeTrigger.retry_wait_elapsed, NodeStatus.ready),

        rule(NodeStatus.recovering, NodeTrigger.recovery_resolved, NodeStatus.ready),
        rule(NodeStatus.recovering, NodeTrigger.fatal_error, NodeStatus.failed),

        rule(NodeStatus.indeterminate, NodeTrigger.resolve_retry, NodeStatus.ready),
        rule(NodeStatus.indeterminate, NodeTrigger.resolve_skip, NodeStatus.skipped),
        rule(NodeStatus.indeterminate, NodeTrigger.resolve_completed, NodeStatus.succeeded),

        rule(NODE_ACTIVE, NodeTrigger.cancel_requested, NodeStatus.cancelled),
    ],
)

RUN_TRANSITIONS: TransitionTable[RunStatus, RunTrigger] = TransitionTable(
    name="run",
    states=RunStatus,
    triggers=RunTrigger,
    initial=RunStatus.created,
    terminal=RUN_TERMINAL,
    rules=[
        rule(RunStatus.created, RunTrigger.started, RunStatus.running),
        rule(RunStatus.created, RunTrigger.fatal_error, RunStatus.failed),

        rule(RunStatus.running, RunTrigger.succeeded, RunStatus.succeeded),
        rule(RunStatus.running, RunTrigger.auth_required, RunStatus.paused_auth),
        rule(RunStatus.running, RunTrigger.approval_requested, RunStatus.waiting_for_approval),
        rule(RunStatus.running, RunTrigger.crash_detected, RunStatus.recovering),
        rule(RunStatus.running, RunTrigger.fatal_error, RunStatus.failed),

        rule(RunStatus.paused_auth, RunTrigger.auth_resolved, RunStatus.running),
        rule(RunStatus.paused_auth, RunTrigger.fatal_error, RunStatus.failed),

        rule(RunStatus.waiting_for_approval, RunTrigger.approved, RunStatus.running),
        rule(RunStatus.waiting_for_approval, RunTrigger.rejected, RunStatus.failed),
        rule(RunStatus.waiting_for_approval, RunTrigger.fatal_error, RunStatus.failed),

        rule(RunStatus.recovering, RunTrigger.recovery_resolved, RunStatus.running),
        rule(RunStatus.recovering, RunTrigger.approval_requested, RunStatus.waiting_for_approval),
        rule(RunStatus.recovering, RunTrigger.fatal_error, RunStatus.failed),

        rule(RUN_ACTIVE, RunTrigger.cancel_requested, RunStatus.cancelled),
    ],
)

NODE_INITIAL: NodeStatus = NODE_TRANSITIONS.initial
RUN_INITIAL: RunStatus = RUN_TRANSITIONS.initial


def next_node_status(current: NodeStatus, trigger: NodeTrigger) -> NodeStatus:
    return NODE_TRANSITIONS.apply(current, trigger)


def next_run_status(current: RunStatus, trigger: RunTrigger) -> RunStatus:
    return RUN_TRANSITIONS.apply(current, trigger)