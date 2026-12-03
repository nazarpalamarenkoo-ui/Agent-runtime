from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_runtime.common.ids import ArtifactId, CallId, RunId
from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.errors import ErrorCode, create_structured_error
from agent_runtime.contracts.events import Actor, NodeTransitionData
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
    is_terminal_node_status,
)
from agent_runtime.state_machine.errors import (
    IntentOpen,
    InvalidTransition,
    MissingTransitionData,
)
from agent_runtime.state_machine.planner import (
    ATTEMPT_INCREMENT_TRIGGERS,
    INTENT_BLOCKED_TRIGGERS,
    RESOLVE_TRIGGERS,
    NodeSnapshot,
    RunSnapshot,
    plan_node_transition,
    plan_run_transition,
)
from agent_runtime.state_machine.replay import fold_node_events
from agent_runtime.state_machine.tables import NODE_TRANSITIONS


def _now() -> datetime:
    return datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)


def _node_key(node_id: str = "node_a", iteration: int = 1) -> NodeKey:
    return NodeKey.of(RunId("run_1"), node_id, iteration)


def test_fatal_error_requires_structured_error() -> None:
    """Trigger 'fatal_error' must have an error provided."""
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=NodeStatus.running)

    # Missing error -> raises MissingTransitionData
    with pytest.raises(MissingTransitionData) as exc:
        plan_node_transition(snapshot, NodeTrigger.fatal_error, Actor.engine, now, error=None)
    assert "fatal_error" in str(exc.value)

    # With error -> succeeds and sets terminal state
    err = create_structured_error(ErrorCode.internal_error, "Fatal failure")
    plan = plan_node_transition(snapshot, NodeTrigger.fatal_error, Actor.engine, now, error=err)
    assert plan.new_status == NodeStatus.failed
    assert plan.update.error == err
    assert plan.update.finished_at == now


def test_retryable_error_requirements() -> None:
    """Trigger 'retryable_error' requires an error and retry_at strictly in the future."""
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=NodeStatus.running)
    err = create_structured_error(ErrorCode.llm_rate_limit, "Rate limited")

    # 1. Missing error
    with pytest.raises(MissingTransitionData) as exc:
        plan_node_transition(
            snapshot,
            NodeTrigger.retryable_error,
            Actor.engine,
            now,
            error=None,
            retry_at=now + timedelta(seconds=5),
        )
    assert "requires 'error'" in str(exc.value)

    # 2. Missing retry_at
    with pytest.raises(MissingTransitionData) as exc:
        plan_node_transition(
            snapshot,
            NodeTrigger.retryable_error,
            Actor.engine,
            now,
            error=err,
            retry_at=None,
        )
    assert "requires 'retry_at'" in str(exc.value)

    # 3. retry_at in the past or present (retry_at <= now)
    with pytest.raises(MissingTransitionData) as exc:
        plan_node_transition(
            snapshot,
            NodeTrigger.retryable_error,
            Actor.engine,
            now,
            error=err,
            retry_at=now,
        )
    assert "strictly in the future" in str(exc.value)

    # 4. Valid retryable error -> transitions to retry_wait
    future = now + timedelta(seconds=10)
    plan = plan_node_transition(
        snapshot,
        NodeTrigger.retryable_error,
        Actor.engine,
        now,
        error=err,
        retry_at=future,
    )
    assert plan.new_status == NodeStatus.retry_wait
    assert plan.update.retry_at == future
    assert plan.update.error == err


def test_succeeded_requires_output_or_output_artifact() -> None:
    """Trigger 'succeeded' requires either inline output or output_artifact."""
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=NodeStatus.running)

    # Missing both -> raises MissingTransitionData
    with pytest.raises(MissingTransitionData) as exc:
        plan_node_transition(snapshot, NodeTrigger.succeeded, Actor.engine, now)
    assert "requires output" in str(exc.value)

    # With inline output -> succeeds
    out_data = cast(JsonData, {"result": 42})
    plan_inline = plan_node_transition(snapshot, NodeTrigger.succeeded, Actor.engine, now, output=out_data)
    assert plan_inline.new_status == NodeStatus.succeeded
    assert plan_inline.update.output == out_data
    assert plan_inline.update.output_artifact is None

    # With output artifact -> succeeds
    art_id = ArtifactId("artifact_1")
    plan_art = plan_node_transition(snapshot, NodeTrigger.succeeded, Actor.engine, now, output_artifact=art_id)
    assert plan_art.new_status == NodeStatus.succeeded
    assert plan_art.update.output is None
    assert plan_art.update.output_artifact == art_id


def test_resolve_completed_permits_empty_output() -> None:
    """Architectural decision: resolve_completed permits empty output when transitioning to succeeded."""
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=NodeStatus.indeterminate)

    plan = plan_node_transition(
        snapshot,
        NodeTrigger.resolve_completed,
        Actor.user,
        now,
        output=None,
        output_artifact=None,
    )
    assert plan.new_status == NodeStatus.succeeded
    assert plan.update.output is None
    assert plan.update.output_artifact is None


def test_invalid_transition_raises_error() -> None:
    """Attempting an invalid state transition raises InvalidTransition."""
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=NodeStatus.pending)

    with pytest.raises(InvalidTransition):
        plan_node_transition(snapshot, NodeTrigger.succeeded, Actor.engine, now, output=cast(JsonData, {}))


@pytest.mark.parametrize("blocked_trigger", list(INTENT_BLOCKED_TRIGGERS))
def test_intent_guard_blocks_sensitive_triggers(blocked_trigger: NodeTrigger) -> None:
    """When a node has an open intent, triggers in INTENT_BLOCKED_TRIGGERS must raise IntentOpen."""
    now = _now()
    snapshot = NodeSnapshot(
        key=_node_key(),
        status=NodeStatus.running,
        has_open_intent=True,
        open_call_ids=(CallId("call_open_1"),),
    )

    err = create_structured_error(ErrorCode.internal_error, "Err")
    out = cast(JsonData, {"done": True})
    future = now + timedelta(seconds=10)

    with pytest.raises(IntentOpen) as exc:
        plan_node_transition(
            snapshot,
            blocked_trigger,
            Actor.engine,
            now,
            error=err,
            output=out,
            retry_at=future,
        )
    assert "open tool intent" in str(exc.value)


def test_intent_guard_allows_uncertain_and_crash_triggers() -> None:
    """Triggers handling crashes or timeouts (outcome_unknown, crash_with_intent) bypass intent guard."""
    now = _now()
    snapshot = NodeSnapshot(
        key=_node_key(),
        status=NodeStatus.running,
        has_open_intent=True,
        open_call_ids=(CallId("call_open_1"),),
    )

    # 1. outcome_unknown moves to indeterminate without error
    plan_timeout = plan_node_transition(snapshot, NodeTrigger.outcome_unknown, Actor.engine, now)
    assert plan_timeout.new_status == NodeStatus.indeterminate

    # 2. crash_with_intent moves to indeterminate without error
    plan_crash = plan_node_transition(snapshot, NodeTrigger.crash_with_intent, Actor.engine, now)
    assert plan_crash.new_status == NodeStatus.indeterminate

@pytest.mark.parametrize(
    ("start_status", "increment_trigger"),
    [
        (NodeStatus.retry_wait, NodeTrigger.retry_wait_elapsed),
        (NodeStatus.recovering, NodeTrigger.recovery_resolved),
        (NodeStatus.indeterminate, NodeTrigger.resolve_retry),
    ],
)
def test_attempt_increments_only_on_specified_triggers(
    start_status: NodeStatus, increment_trigger: NodeTrigger
) -> None:
    """Verify that only triggers in ATTEMPT_INCREMENT_TRIGGERS increment attempt counter."""
    assert increment_trigger in ATTEMPT_INCREMENT_TRIGGERS
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=start_status, attempt=1)

    plan = plan_node_transition(snapshot, increment_trigger, Actor.engine, now)
    assert plan.new_attempt == 2
    assert plan.update.attempt == 2
    assert plan.event.attempt == 2


@pytest.mark.parametrize(
    ("start_status", "non_increment_trigger"),
    [
        (NodeStatus.ready, NodeTrigger.started),
        (NodeStatus.running, NodeTrigger.auth_blocked),
        (NodeStatus.pending, NodeTrigger.dependencies_satisfied),
        (NodeStatus.waiting_for_approval, NodeTrigger.approved),
    ],
)
def test_attempt_does_not_increment_on_other_triggers(
    start_status: NodeStatus, non_increment_trigger: NodeTrigger
) -> None:
    """Explicitly verify that started, auth_blocked, etc., do NOT increment attempt."""
    assert non_increment_trigger not in ATTEMPT_INCREMENT_TRIGGERS
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=start_status, attempt=3)

    plan = plan_node_transition(snapshot, non_increment_trigger, Actor.engine, now)
    assert plan.new_attempt == 3
    assert plan.update.attempt == 3

@pytest.mark.parametrize("resolve_trigger", list(RESOLVE_TRIGGERS))
def test_resolve_triggers_abandon_open_intents(resolve_trigger: NodeTrigger) -> None:
    """Operator resolution triggers (resolve_*) must mark open intents as abandoned."""
    now = _now()
    open_id1 = CallId("call_1")
    open_id2 = CallId("call_2")
    snapshot = NodeSnapshot(
        key=_node_key(),
        status=NodeStatus.indeterminate,
        attempt=1,
        open_call_ids=(open_id1, open_id2),
    )

    plan = plan_node_transition(snapshot, resolve_trigger, Actor.user, now)
    assert set(plan.abandoned_intents) == {open_id1, open_id2}


def test_non_resolve_triggers_do_not_abandon_intents() -> None:
    """Non-resolution triggers must not populate abandoned_intents."""
    now = _now()
    snapshot = NodeSnapshot(key=_node_key(), status=NodeStatus.ready, attempt=1)

    plan = plan_node_transition(snapshot, NodeTrigger.started, Actor.engine, now)
    assert plan.abandoned_intents == ()

def test_plan_run_transition_lifecycle() -> None:
    """Verify run transition planning sets started_at, finished_at, and handles error invariants."""
    now = _now()
    run_snap = RunSnapshot(run_id=RunId("run_1"), status=RunStatus.created, created_at=now)

    # 1. created -> running sets started_at
    plan_run = plan_run_transition(run_snap, RunTrigger.started, Actor.engine, now)
    assert plan_run.new_status == RunStatus.running
    assert plan_run.update.started_at == now
    assert plan_run.update.finished_at is None

    # 2. running -> succeeded sets finished_at and forbids error
    running_snap = RunSnapshot(
        run_id=RunId("run_1"),
        status=RunStatus.running,
        created_at=now,
        started_at=now,
    )
    plan_succ = plan_run_transition(running_snap, RunTrigger.succeeded, Actor.engine, now + timedelta(seconds=5))
    assert plan_succ.new_status == RunStatus.succeeded
    assert plan_succ.update.finished_at == now + timedelta(seconds=5)

    # 3. fatal_error requires error
    with pytest.raises(MissingTransitionData):
        plan_run_transition(running_snap, RunTrigger.fatal_error, Actor.engine, now, error=None)

    err = create_structured_error(ErrorCode.internal_error, "Pipeline crash")
    plan_fail = plan_run_transition(running_snap, RunTrigger.fatal_error, Actor.engine, now, error=err)
    assert plan_fail.new_status == RunStatus.failed
    assert plan_fail.update.error == err

def test_fold_node_events_empty() -> None:
    """Folding an empty sequence returns the default initial state."""
    state = fold_node_events([])
    assert state.status == NodeStatus.pending
    assert state.attempt == 1
    assert state.iteration == 1
    assert state.transitions_count == 0


def test_fold_node_events_sequence_break_raises_error() -> None:
    """Inconsistent from_status sequence raises ValueError."""
    ev1 = NodeTransitionData(
        from_status=NodeStatus.pending,
        to_status=NodeStatus.ready,
        trigger=NodeTrigger.dependencies_satisfied,
        actor=Actor.engine,
        attempt=1,
        iteration=1,
    )
    # Broken link: expects from_status=ready, but gets pending
    ev2 = NodeTransitionData(
        from_status=NodeStatus.pending,
        to_status=NodeStatus.running,
        trigger=NodeTrigger.started,
        actor=Actor.engine,
        attempt=1,
        iteration=1,
    )

    with pytest.raises(ValueError) as exc:
        fold_node_events([ev1, ev2])
    assert "Broken transition sequence" in str(exc.value)

@settings(max_examples=100, deadline=None)
@given(st.data())
def test_hypothesis_valid_chains_fold_equals_last_plan(data: st.DataObject) -> None:
    now = datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)
    key = _node_key(node_id="hypo_node", iteration=1)

    snapshot = NodeSnapshot(key=key, status=NodeStatus.pending, attempt=1)
    events: list[NodeTransitionData] = []

    # Draw a sequence length of up to 20 transitions
    max_steps = data.draw(st.integers(min_value=1, max_value=20))

    for step in range(max_steps):
        if is_terminal_node_status(snapshot.status):
            break

        allowed_triggers = list(NODE_TRANSITIONS.allowed(snapshot.status))
        if not allowed_triggers:
            break

        if snapshot.has_open_intent:
            allowed_triggers = [t for t in allowed_triggers if t not in INTENT_BLOCKED_TRIGGERS]
        else:
            allowed_triggers = [
                t for t in allowed_triggers
                if t not in (NodeTrigger.crash_with_intent, NodeTrigger.outcome_unknown)
            ]

        if not allowed_triggers:
            break

        # Draw a valid trigger from the filtered allowed set
        trigger = data.draw(st.sampled_from(allowed_triggers))

        # Provide valid arguments according to trigger contract
        error_arg = None
        retry_at_arg = None
        output_arg = None

        if trigger == NodeTrigger.fatal_error:
            error_arg = create_structured_error(ErrorCode.internal_error, f"Fatal step {step}")
        elif trigger == NodeTrigger.retryable_error:
            error_arg = create_structured_error(ErrorCode.llm_rate_limit, f"Retryable step {step}")
            retry_at_arg = now + timedelta(seconds=10 + step)
        elif trigger == NodeTrigger.succeeded:
            output_arg = cast(JsonData, {"step": step})

        # Advance simulated time
        now += timedelta(seconds=1)

        # Plan next transition
        plan = plan_node_transition(
            snapshot,
            trigger,
            Actor.engine,
            now,
            error=error_arg,
            retry_at=retry_at_arg,
            output=output_arg,
        )

        assert isinstance(plan.event.data, NodeTransitionData)
        events.append(plan.event.data)

        # Update snapshot for next step
        has_intent = snapshot.has_open_intent
        if trigger in (NodeTrigger.crash_with_intent, NodeTrigger.outcome_unknown):
            has_intent = True
        elif trigger in RESOLVE_TRIGGERS:
            has_intent = False

        snapshot = NodeSnapshot(
            key=key,
            status=plan.new_status,
            attempt=plan.new_attempt,
            has_open_intent=has_intent,
            started_at=plan.update.started_at,
        )

    # Fundamental Property: Projection == Fold
    if events:
        replayed = fold_node_events(events)
        assert replayed.status == snapshot.status
        assert replayed.attempt == snapshot.attempt
        assert replayed.iteration == snapshot.key.iteration
        assert replayed.transitions_count == len(events)