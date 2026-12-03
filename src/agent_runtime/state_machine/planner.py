from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from agent_runtime.common.ids import ArtifactId, CallId, RunId
from agent_runtime.contracts.base import JsonData, SpecId, StrictInt, UtcDatetime
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import (
    Actor,
    EventDraft,
    EventType,
    NodeTransitionData,
    RunTransitionData,
)
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
    is_terminal_node_status,
    is_terminal_run_status,
)
from agent_runtime.state_machine.errors import IntentOpen, MissingTransitionData
from agent_runtime.state_machine.tables import NODE_TRANSITIONS, RUN_TRANSITIONS

ATTEMPT_INCREMENT_TRIGGERS: Final[frozenset[NodeTrigger]] = frozenset({
    NodeTrigger.retry_wait_elapsed,
    NodeTrigger.recovery_resolved,
    NodeTrigger.resolve_retry,
})

RESOLVE_TRIGGERS: Final[frozenset[NodeTrigger]] = frozenset({
    NodeTrigger.resolve_retry,
    NodeTrigger.resolve_skip,
    NodeTrigger.resolve_completed,
    NodeTrigger.cancel_requested,
})

RUNNING_INTENT_REQUIRED_TRIGGERS: Final[frozenset[NodeTrigger]] = frozenset({
    NodeTrigger.crash_with_intent,
    NodeTrigger.outcome_unknown,
})

RUNNING_INTENT_FORBIDDEN_TRIGGERS: Final[frozenset[NodeTrigger]] = frozenset({
    NodeTrigger.succeeded,
    NodeTrigger.retryable_error,
    NodeTrigger.fatal_error,
    NodeTrigger.cancel_requested,
    NodeTrigger.crash_no_intent,
    NodeTrigger.auth_blocked,
    NodeTrigger.approval_requested,
})

INTENT_BLOCKED_TRIGGERS: Final[frozenset[NodeTrigger]] = RUNNING_INTENT_FORBIDDEN_TRIGGERS


def allowed_intent_triggers(
    status: NodeStatus,
    has_open_intent: bool,
    has_completed_mutations: bool = False,
) -> frozenset[NodeTrigger]:
    """Explicitly resolves the exact set of allowed triggers for (status, has_open_intent, has_completed_mutations)."""
    base_allowed = NODE_TRANSITIONS.allowed(status)

    if status == NodeStatus.running:
        if has_open_intent:
            return base_allowed & RUNNING_INTENT_REQUIRED_TRIGGERS
        if has_completed_mutations:
            # Succeeded is allowed (if completing normally), or crash_with_intent (if crashed to prevent duplicates).
            # crash_no_intent is strictly forbidden!
            return base_allowed - {NodeTrigger.crash_no_intent, NodeTrigger.outcome_unknown}
        return base_allowed - RUNNING_INTENT_REQUIRED_TRIGGERS

    if status == NodeStatus.indeterminate:
        return base_allowed

    if has_open_intent:
        return frozenset()
    return base_allowed


def check_intent_guard(
    status: NodeStatus,
    trigger: NodeTrigger,
    has_open_intent: bool,
    has_completed_mutations: bool = False,
) -> None:
    """Enforces explicit intent guard rules based on (status, trigger, has_open_intent, has_completed_mutations)."""
    allowed = allowed_intent_triggers(status, has_open_intent, has_completed_mutations)
    if trigger in allowed:
        return

    if status == NodeStatus.running:
        if has_open_intent:
            raise IntentOpen(
                f"Cannot fire trigger '{trigger.value}' while node has an open tool intent in 'running' status. "
                "Allowed: crash_with_intent, outcome_unknown."
            )
        if trigger == NodeTrigger.crash_with_intent and not has_completed_mutations:
            raise MissingTransitionData(
                "Trigger 'crash_with_intent' requires an open tool intent or completed write mutations."
            )
        if trigger == NodeTrigger.crash_no_intent and has_completed_mutations:
            raise IntentOpen(
                "Cannot fire 'crash_no_intent' when write mutations have already completed; "
                "use 'crash_with_intent' to avoid duplicate side-effects."
            )
        if trigger in RUNNING_INTENT_REQUIRED_TRIGGERS:
            raise MissingTransitionData(
                f"Trigger '{trigger.value}' requires an open tool intent (none currently open)."
            )

    if has_open_intent:
        raise IntentOpen(f"Node cannot have an open tool intent in state '{status.value}'.")
    raise MissingTransitionData(f"Trigger '{trigger.value}' is not allowed in state '{status.value}'.")


@dataclass(frozen=True, slots=True)
class NodeSnapshot:
    key: NodeKey
    status: NodeStatus
    attempt: int = 1
    has_open_intent: bool = False
    has_completed_mutations: bool = False
    open_call_ids: tuple[CallId, ...] = ()
    started_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.open_call_ids and not self.has_open_intent:
            object.__setattr__(self, "has_open_intent", True)


@dataclass(frozen=True, slots=True)
class NodeUpdate:
    status: NodeStatus
    attempt: int
    started_at: datetime | None = None
    finished_at: datetime | None = None
    retry_at: datetime | None = None
    output: JsonData = None
    output_artifact: ArtifactId | None = None
    error: StructuredError | None = None


@dataclass(frozen=True, slots=True)
class NodePlan:
    new_status: NodeStatus
    new_attempt: int
    update: NodeUpdate
    event: EventDraft
    abandoned_intents: tuple[CallId, ...] = ()


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    run_id: RunId
    status: RunStatus
    created_at: datetime
    started_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class RunUpdate:
    status: RunStatus
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: StructuredError | None = None


@dataclass(frozen=True, slots=True)
class RunPlan:
    new_status: RunStatus
    update: RunUpdate
    event: EventDraft


def plan_node_transition(
    snapshot: NodeSnapshot,
    trigger: NodeTrigger,
    actor: Actor,
    now: datetime,
    *,
    error: StructuredError | None = None,
    retry_at: datetime | None = None,
    output: JsonData = None,
    output_artifact: ArtifactId | None = None,
) -> NodePlan:
    new_status = NODE_TRANSITIONS.apply(snapshot.status, trigger)

    check_intent_guard(
        snapshot.status,
        trigger,
        snapshot.has_open_intent,
        snapshot.has_completed_mutations,
    )

    if trigger == NodeTrigger.fatal_error:
        if error is None:
            raise MissingTransitionData("Trigger 'fatal_error' requires 'error' (StructuredError)")

    elif trigger == NodeTrigger.retryable_error:
        if error is None:
            raise MissingTransitionData("Trigger 'retryable_error' requires 'error' (StructuredError)")
        if retry_at is None:
            raise MissingTransitionData("Trigger 'retryable_error' requires 'retry_at'")
        if retry_at <= now:
            raise MissingTransitionData(
                f"Trigger 'retryable_error' requires 'retry_at' to be strictly in the future "
                f"(retry_at={retry_at} <= now={now})"
            )

    elif trigger == NodeTrigger.succeeded:
        if output is None and output_artifact is None:
            raise MissingTransitionData(
                "Trigger 'succeeded' requires output (either 'output' or 'output_artifact')"
            )

    if trigger in ATTEMPT_INCREMENT_TRIGGERS:
        new_attempt = snapshot.attempt + 1
    else:
        new_attempt = snapshot.attempt

    if snapshot.status == NodeStatus.indeterminate or trigger in RESOLVE_TRIGGERS:
        abandoned_intents = snapshot.open_call_ids
    else:
        abandoned_intents = ()

    started_at = snapshot.started_at
    if new_status == NodeStatus.running and started_at is None:
        started_at = now
        
    finished_at = now if is_terminal_node_status(new_status) else None
    
    if started_at is not None and finished_at is not None and finished_at < started_at:
        finished_at = started_at
        
    if new_status == NodeStatus.failed and error is None:
        if trigger == NodeTrigger.rejected:
            error = StructuredError.create(
                code=ErrorCode.policy_denied,
                message="Approval was rejected",
            )
        elif trigger == NodeTrigger.fatal_error:
            raise MissingTransitionData("Trigger 'fatal_error' requires 'error' (StructuredError)")
        else:
            raise MissingTransitionData(f"Transition to 'failed' via '{trigger.value}' requires 'error'")
        
    
    effective_retry_at = retry_at if new_status == NodeStatus.retry_wait else None

    update = NodeUpdate(
        status=new_status,
        attempt=new_attempt,
        started_at=started_at,
        finished_at=finished_at,
        retry_at=effective_retry_at,
        output=output,
        output_artifact=output_artifact,
        error=error,
    )

    event_data = NodeTransitionData(
        from_status=snapshot.status,
        to_status=new_status,
        trigger=trigger,
        actor=actor,
        attempt=new_attempt,
        iteration=snapshot.key.iteration,
    )
    event = EventDraft(
        type=EventType.node_transition,
        run_id=snapshot.key.run_id,
        node_id=snapshot.key.node_id,
        iteration=snapshot.key.iteration,
        attempt=new_attempt,
        error_code=error.code if error else None,
        data=event_data,
    )

    return NodePlan(
        new_status=new_status,
        new_attempt=new_attempt,
        update=update,
        event=event,
        abandoned_intents=abandoned_intents,
    )


def plan_run_transition(
    snapshot: RunSnapshot,
    trigger: RunTrigger,
    actor: Actor,
    now: datetime,
    *,
    error: StructuredError | None = None,
) -> RunPlan:
    new_status = RUN_TRANSITIONS.apply(snapshot.status, trigger)

    if trigger == RunTrigger.fatal_error and error is None:
        raise MissingTransitionData("Run trigger 'fatal_error' requires 'error'")
    if new_status == RunStatus.failed and error is None:
        raise MissingTransitionData("Run transition to 'failed' requires 'error'")
    if new_status == RunStatus.succeeded and error is not None:
        raise MissingTransitionData("Run transition to 'succeeded' cannot have an error")

    started_at = snapshot.started_at
    if new_status == RunStatus.running and started_at is None:
        started_at = now
        
    finished_at = now if is_terminal_run_status(new_status) else None

    if started_at is not None and finished_at is not None and finished_at < started_at:
        finished_at = started_at
        
    update = RunUpdate(
        status=new_status,
        started_at=started_at,
        finished_at=finished_at,
        error=error,
    )

    event_data = RunTransitionData(
        from_status=snapshot.status,
        to_status=new_status,
        trigger=trigger,
        actor=actor,
    )
    event = EventDraft(
        type=EventType.run_transition,
        run_id=snapshot.run_id,
        error_code=error.code if error else None,
        data=event_data,
    )

    return RunPlan(
        new_status=new_status,
        update=update,
        event=event,
    )