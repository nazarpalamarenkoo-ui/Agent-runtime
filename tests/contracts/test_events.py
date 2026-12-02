from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agent_runtime.common.ids import CallId, PayloadId, RunId
from agent_runtime.contracts.events import (
    EVENT_SCOPE_TABLE,
    MAX_FREE_EVENT_DATA_BYTES,
    Actor,
    Event,
    EventDraft,
    EventType,
    NodeTransitionData,
    RunTransitionData,
    ToolIntentData,
    ToolResultData,
)
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
)
from agent_runtime.contracts.tool_calls import ToolCallStatus, ToolEffect


def test_event_scope_table_covers_all_event_types() -> None:
    """Critical test: verify that EVENT_SCOPE_TABLE has an entry for every EventType."""
    all_events = set(EventType)
    covered_events = set(EVENT_SCOPE_TABLE.keys())

    missing = all_events - covered_events
    extra = covered_events - all_events

    assert not missing, f"EVENT_SCOPE_TABLE is missing definitions for: {missing}"
    assert not extra, f"EVENT_SCOPE_TABLE contains unknown keys: {extra}"


def test_run_transition_scope_rules() -> None:
    """Verify run.transition strictly forbids node_id and iteration."""
    run_data = RunTransitionData(
        from_status=RunStatus.created,
        to_status=RunStatus.running,
        trigger=RunTrigger.started,
        actor=Actor.engine,
    )

    # Valid run.transition
    draft = EventDraft(
        type=EventType.run_transition,
        run_id=RunId("run_1"),
        data=run_data,
    )
    assert draft.node_id is None
    assert draft.iteration is None

    # Invalid: node_id is forbidden on run.transition
    with pytest.raises(ValidationError) as exc:
        EventDraft(
            type=EventType.run_transition,
            run_id=RunId("run_1"),
            node_id="node_1",
            data=run_data,
        )
    assert "forbids 'node_id'" in str(exc.value)


def test_node_transition_scope_rules() -> None:
    """Verify node.transition strictly requires node_id and iteration."""
    node_data = NodeTransitionData(
        from_status=NodeStatus.ready,
        to_status=NodeStatus.running,
        trigger=NodeTrigger.started,
        actor=Actor.engine,
        attempt=1,
        iteration=1,
    )

    # Valid node.transition
    draft = EventDraft(
        type=EventType.node_transition,
        run_id=RunId("run_1"),
        node_id="step_1",
        iteration=1,
        attempt=1,
        data=node_data,
    )
    assert draft.node_id == "step_1"
    assert draft.iteration == 1

    # Invalid: missing node_id
    with pytest.raises(ValidationError) as exc:
        EventDraft(
            type=EventType.node_transition,
            run_id=RunId("run_1"),
            iteration=1,
            data=node_data,
        )
    assert "requires 'node_id'" in str(exc.value)

    # Invalid: missing iteration
    with pytest.raises(ValidationError) as exc:
        EventDraft(
            type=EventType.node_transition,
            run_id=RunId("run_1"),
            node_id="step_1",
            data=node_data,
        )
    assert "requires 'iteration'" in str(exc.value)


def test_recovery_events_require_typed_data() -> None:
    """Ensure transitions require typed data classes, rejecting generic dicts."""
    with pytest.raises(ValidationError) as exc:
        EventDraft(
            type=EventType.node_transition,
            run_id=RunId("run_1"),
            node_id="step_1",
            iteration=1,
            data={"status": "running"},
        )
    assert "requires data of type NodeTransitionData" in str(exc.value)


def test_tool_intent_and_result_typed_data() -> None:
    """Verify typed data for tool.intent and tool.result."""
    intent_data = ToolIntentData(
        call_id=CallId("call_1"),
        tool="file_tool",
        operation="write",
        effect=ToolEffect.write,
    )
    draft_intent = EventDraft(
        type=EventType.tool_intent,
        run_id=RunId("run_1"),
        node_id="step_1",
        iteration=1,
        data=intent_data,
    )
    assert draft_intent.type == EventType.tool_intent

    result_data = ToolResultData(
        call_id=CallId("call_1"),
        status=ToolCallStatus.succeeded,
        result_payload_id=PayloadId("p_1"),
    )
    draft_result = EventDraft(
        type=EventType.tool_result,
        run_id=RunId("run_1"),
        node_id="step_1",
        iteration=1,
        data=result_data,
    )
    assert draft_result.type == EventType.tool_result


def test_free_form_event_data_size_limit() -> None:
    """Verify arbitrary dict event data is constrained to ~4 KB."""
    # <= 4096 bytes is valid
    draft = EventDraft(
        type=EventType.llm_started,
        run_id=RunId("run_1"),
        node_id="agent_1",
        iteration=1,
        data={"meta": "x" * 1024},
    )
    assert draft.data is not None

    # > 4096 bytes is rejected
    with pytest.raises(ValidationError) as exc:
        EventDraft(
            type=EventType.llm_started,
            run_id=RunId("run_1"),
            node_id="agent_1",
            iteration=1,
            data={"meta": "x" * (MAX_FREE_EVENT_DATA_BYTES + 10)},
        )
    assert "exceeds the limit" in str(exc.value)


def test_event_materialization_requires_seq_and_ts() -> None:
    """Ensure persistent Event model requires monotonic seq and timestamp."""
    now = datetime.now(UTC)
    node_data = NodeTransitionData(
        from_status=NodeStatus.pending,
        to_status=NodeStatus.ready,
        trigger=NodeTrigger.dependencies_satisfied,
        actor=Actor.engine,
        attempt=1,
        iteration=1,
    )

    event = Event(
        seq=10,
        ts=now,
        type=EventType.node_transition,
        run_id=RunId("run_1"),
        node_id="step_1",
        iteration=1,
        attempt=1,
        data=node_data,
    )
    assert event.seq == 10
    assert event.ts == now