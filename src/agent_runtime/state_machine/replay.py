from collections.abc import Iterable
from dataclasses import dataclass

from agent_runtime.common.ids import CallId
from agent_runtime.contracts.events import (
    Event,
    EventType,
    NodeTransitionData,
    ToolIntentData,
    ToolResultData,
)
from agent_runtime.contracts.states import NodeStatus
from agent_runtime.contracts.tool_calls import ToolCallStatus


@dataclass(frozen=True, slots=True)
class ReplayedNodeState:
    status: NodeStatus
    attempt: int
    iteration: int
    transitions_count: int


def fold_node_events(events: Iterable[NodeTransitionData | Event]) -> ReplayedNodeState:
    current_status = NodeStatus.pending
    current_attempt = 1
    current_iteration = 1
    count = 0

    for item in events:
        data: NodeTransitionData = item.data if isinstance(item, Event) else item  # type: ignore[assignment]
        if not isinstance(data, NodeTransitionData):
            continue

        if data.from_status != current_status:
            raise ValueError(
                f"Broken transition sequence in event #{count}: "
                f"expected from_status '{current_status.value}', got '{data.from_status.value}'"
            )

        current_status = data.to_status
        current_attempt = data.attempt
        current_iteration = data.iteration
        count += 1

    return ReplayedNodeState(
        status=current_status,
        attempt=current_attempt,
        iteration=current_iteration,
        transitions_count=count,
    )


def fold_tool_events(events: Iterable[Event]) -> dict[CallId, ToolCallStatus]:
    state: dict[CallId, ToolCallStatus] = {}

    for ev in events:
        if ev.type == EventType.tool_intent and isinstance(ev.data, ToolIntentData):
            state[ev.data.call_id] = ToolCallStatus.intent
        elif ev.type in (EventType.tool_result, EventType.tool_failed, EventType.tool_abandoned):
            if isinstance(ev.data, ToolResultData):
                state[ev.data.call_id] = ev.data.status

    return state