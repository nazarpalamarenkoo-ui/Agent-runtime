import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Self

from pydantic import Field, model_validator

from agent_runtime.common.ids import CallId, PayloadId, RunId
from agent_runtime.common.redaction import redact_json_data
from agent_runtime.contracts.agent import OperationName
from agent_runtime.contracts.base import (
    JsonData,
    SpecId,
    StrictInt,
    StrictModel,
    UtcDatetime,
)
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
)
from agent_runtime.contracts.tool_calls import (
    ToolCallStatus,
    ToolEffect,
)

MAX_FREE_EVENT_DATA_BYTES: Final[int] = 4 * 1024


class EventType(StrEnum):
    run_created = "run.created"
    run_transition = "run.transition"
    node_created = "node.created"
    node_transition = "node.transition"

    llm_started = "llm.started"
    llm_completed = "llm.completed"
    llm_failed = "llm.failed"

    knowledge_started = "knowledge.started"
    knowledge_completed = "knowledge.completed"
    knowledge_failed = "knowledge.failed"

    tool_intent = "tool.intent"
    tool_result = "tool.result"
    tool_failed = "tool.failed"
    tool_abandoned = "tool.abandoned"

    policy_denied = "policy.denied"

    approval_requested = "approval.requested"
    approval_approved = "approval.approved"
    approval_rejected = "approval.rejected"

    auth_required = "auth.required"
    auth_resolved = "auth.resolved"

    mcp_connected = "mcp.connected"
    mcp_disconnected = "mcp.disconnected"
    mcp_failed = "mcp.failed"


class Actor(StrEnum):
    engine = "engine"
    user = "user"
    verify_hook = "verify_hook"
    recovery = "recovery"
    system = "system"


class NodeTransitionData(StrictModel):
    from_status: NodeStatus
    to_status: NodeStatus
    trigger: NodeTrigger
    actor: Actor
    attempt: StrictInt = Field(ge=1)
    iteration: StrictInt = Field(ge=1)


class RunTransitionData(StrictModel):
    from_status: RunStatus
    to_status: RunStatus
    trigger: RunTrigger
    actor: Actor


class ToolIntentData(StrictModel):
    call_id: CallId
    tool: SpecId
    operation: OperationName
    effect: ToolEffect


class ToolResultData(StrictModel):
    call_id: CallId
    status: ToolCallStatus
    result_payload_id: PayloadId | None = Field(default=None)
    error: StructuredError | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.status == ToolCallStatus.intent:
            raise ValueError("ToolResultData cannot have status 'intent'")
        if self.status == ToolCallStatus.succeeded and self.error is not None:
            raise ValueError("ToolResultData with status 'succeeded' cannot have an error")
        return self


EventData = (
    NodeTransitionData
    | RunTransitionData
    | ToolIntentData
    | ToolResultData
    | Mapping[str, JsonData]
    | None
)


class Requirement(StrEnum):
    required = "required"
    forbidden = "forbidden"
    optional = "optional"


@dataclass(frozen=True, slots=True)
class ScopeRule:
    node_id: Requirement
    iteration: Requirement


EVENT_SCOPE_TABLE: Final[Mapping[EventType, ScopeRule]] = MappingProxyType({
    EventType.run_created: ScopeRule(node_id=Requirement.forbidden, iteration=Requirement.forbidden),
    EventType.run_transition: ScopeRule(node_id=Requirement.forbidden, iteration=Requirement.forbidden),
    EventType.auth_required: ScopeRule(node_id=Requirement.forbidden, iteration=Requirement.forbidden),
    EventType.auth_resolved: ScopeRule(node_id=Requirement.forbidden, iteration=Requirement.forbidden),

    EventType.node_created: ScopeRule(node_id=Requirement.required, iteration=Requirement.optional),
    EventType.node_transition: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),

    EventType.llm_started: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.llm_completed: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.llm_failed: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),

    EventType.knowledge_started: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.knowledge_completed: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.knowledge_failed: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),

    EventType.tool_intent: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.tool_result: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.tool_failed: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),
    EventType.tool_abandoned: ScopeRule(node_id=Requirement.required, iteration=Requirement.required),

    EventType.policy_denied: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),
    EventType.approval_requested: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),
    EventType.approval_approved: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),
    EventType.approval_rejected: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),

    EventType.mcp_connected: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),
    EventType.mcp_disconnected: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),
    EventType.mcp_failed: ScopeRule(node_id=Requirement.optional, iteration=Requirement.optional),
})


class EventDraft(StrictModel):
    type: EventType
    run_id: RunId
    node_id: SpecId | None = Field(default=None)
    iteration: StrictInt | None = Field(default=None, ge=1)
    attempt: StrictInt | None = Field(default=None, ge=1)
    error_code: ErrorCode | None = Field(default=None)
    data: EventData = Field(default=None)
    payload_id: PayloadId | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_scope_and_payload(self) -> Self:
        rule = EVENT_SCOPE_TABLE.get(self.type)
        if rule is not None:
            if rule.node_id == Requirement.required and self.node_id is None:
                raise ValueError(f"EventType '{self.type.value}' requires 'node_id' to be set")
            if rule.node_id == Requirement.forbidden and self.node_id is not None:
                raise ValueError(f"EventType '{self.type.value}' forbids 'node_id' (must be None)")

            if rule.iteration == Requirement.required and self.iteration is None:
                raise ValueError(f"EventType '{self.type.value}' requires 'iteration' to be set")
            if rule.iteration == Requirement.forbidden and self.iteration is not None:
                raise ValueError(f"EventType '{self.type.value}' forbids 'iteration' (must be None)")

        match self.type:
            case EventType.node_transition:
                if not isinstance(self.data, NodeTransitionData):
                    raise ValueError("EventType 'node.transition' requires data of type NodeTransitionData")
            case EventType.run_transition:
                if not isinstance(self.data, RunTransitionData):
                    raise ValueError("EventType 'run.transition' requires data of type RunTransitionData")
            case EventType.tool_intent:
                if not isinstance(self.data, ToolIntentData):
                    raise ValueError("EventType 'tool.intent' requires data of type ToolIntentData")
            case EventType.tool_result | EventType.tool_failed | EventType.tool_abandoned:
                if not isinstance(self.data, ToolResultData):
                    raise ValueError(f"EventType '{self.type.value}' requires data of type ToolResultData")
            case _:
                if isinstance(self.data, Mapping):
                    raw = json.dumps(self.data, ensure_ascii=False)
                    size = len(raw.encode("utf-8"))
                    if size > MAX_FREE_EVENT_DATA_BYTES:
                        raise ValueError(
                            f"Free-form event data serialized size ({size} bytes) "
                            f"exceeds the limit of {MAX_FREE_EVENT_DATA_BYTES} bytes"
                        )

        return self


class Event(EventDraft):
    seq: StrictInt = Field(ge=1)
    ts: UtcDatetime