from enum import StrEnum


class RunStatus(StrEnum):
    created = "created"
    running = "running"
    paused_auth = "paused_auth"
    waiting_for_approval = "waiting_for_approval"
    recovering = "recovering"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class NodeStatus(StrEnum):
    pending = "pending"
    ready = "ready"
    running = "running"
    waiting_for_approval = "waiting_for_approval"
    retry_wait = "retry_wait"
    recovering = "recovering"
    indeterminate = "indeterminate"
    succeeded = "succeeded"
    failed = "failed"
    skipped = "skipped"
    cancelled = "cancelled"


class NodeTrigger(StrEnum):
    dependencies_satisfied = "dependencies_satisfied"
    started = "started"
    succeeded = "succeeded"

    retryable_error = "retryable_error"
    fatal_error = "fatal_error"

    approval_requested = "approval_requested"
    approved = "approved"
    rejected = "rejected"
    auth_blocked = "auth_blocked"

    resolve_retry = "resolve_retry"
    resolve_skip = "resolve_skip"
    resolve_completed = "resolve_completed"

    retry_wait_elapsed = "retry_wait_elapsed"
    branch_not_selected = "branch_not_selected"
    predecessor_skipped = "predecessor_skipped"

    crash_no_intent = "crash_no_intent"
    crash_with_intent = "crash_with_intent"
    outcome_unknown = "outcome_unknown"
    recovery_resolved = "recovery_resolved"

    cancel_requested = "cancel_requested"


class RunTrigger(StrEnum):
    started = "started"
    succeeded = "succeeded"

    auth_required = "auth_required"
    auth_resolved = "auth_resolved"

    approval_requested = "approval_requested"
    approved = "approved"
    rejected = "rejected"

    crash_detected = "crash_detected"
    recovery_resolved = "recovery_resolved"

    fatal_error = "fatal_error"
    cancel_requested = "cancel_requested"


TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset({
    RunStatus.succeeded,
    RunStatus.failed,
    RunStatus.cancelled,
})

TERMINAL_NODE_STATUSES: frozenset[NodeStatus] = frozenset({
    NodeStatus.succeeded,
    NodeStatus.failed,
    NodeStatus.skipped,
    NodeStatus.cancelled,
})


def is_terminal_run_status(status: RunStatus) -> bool:
    return status in TERMINAL_RUN_STATUSES


def is_terminal_node_status(status: NodeStatus) -> bool:
    return status in TERMINAL_NODE_STATUSES