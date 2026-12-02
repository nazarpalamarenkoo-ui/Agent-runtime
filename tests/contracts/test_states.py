from agent_runtime.contracts.states import NodeStatus, NodeTrigger
from agent_runtime.state_machine.tables import NODE_TRANSITIONS, next_node_status


def test_old_manual_triggers_removed() -> None:
    """Verify that old manual_* triggers no longer exist on NodeTrigger."""
    assert not hasattr(NodeTrigger, "manual_retry")
    assert not hasattr(NodeTrigger, "manual_skip")
    assert not hasattr(NodeTrigger, "manual_mark_completed")


def test_three_resolution_triggers() -> None:
    """Test the three resolution triggers from indeterminate state."""
    # 1. resolve_retry -> ready
    assert next_node_status(NodeStatus.indeterminate, NodeTrigger.resolve_retry) == NodeStatus.ready

    # 2. resolve_skip -> skipped
    assert next_node_status(NodeStatus.indeterminate, NodeTrigger.resolve_skip) == NodeStatus.skipped

    # 3. resolve_completed -> succeeded
    assert next_node_status(NodeStatus.indeterminate, NodeTrigger.resolve_completed) == NodeStatus.succeeded


def test_outcome_unknown_and_crash_with_intent() -> None:
    """Verify outcome_unknown and crash_with_intent transition running to indeterminate."""
    # Call with open intent timed out (outcome unknown)
    assert next_node_status(NodeStatus.running, NodeTrigger.outcome_unknown) == NodeStatus.indeterminate

    # Node crashed with open intent (remains for recovery)
    assert next_node_status(NodeStatus.running, NodeTrigger.crash_with_intent) == NodeStatus.indeterminate


def test_running_and_indeterminate_transition_snapshots() -> None:
    """Snapshot test of allowed transitions for active uncertain states."""
    # Allowed transitions from 'running'
    running_allowed = NODE_TRANSITIONS.allowed(NodeStatus.running)
    assert running_allowed == frozenset({
        NodeTrigger.succeeded,
        NodeTrigger.retryable_error,
        NodeTrigger.fatal_error,
        NodeTrigger.approval_requested,
        NodeTrigger.auth_blocked,
        NodeTrigger.crash_no_intent,
        NodeTrigger.crash_with_intent,
        NodeTrigger.outcome_unknown,
        NodeTrigger.cancel_requested,
    })

    # Allowed transitions from 'indeterminate'
    indeterminate_allowed = NODE_TRANSITIONS.allowed(NodeStatus.indeterminate)
    assert indeterminate_allowed == frozenset({
        NodeTrigger.resolve_retry,
        NodeTrigger.resolve_skip,
        NodeTrigger.resolve_completed,
        NodeTrigger.cancel_requested,
    })