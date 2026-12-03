from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final

from pydantic import Field

from agent_runtime.common.ids import PayloadId
from agent_runtime.contracts.base import (
    JsonData,
    SpecId,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
)
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.contracts.nodes import ApprovalPolicyMode

MAX_HARNESS_STEPS: Final[int] = 100
MAX_TOOL_CALLS_PER_RUN: Final[int] = 200
MAX_POLICY_DENIALS: Final[int] = 8
MAX_OBSERVATION_BYTES: Final[int] = 64 * 1024


class ReasoningMode(StrEnum):
    native = "native"
    react = "react"
    reflexion = "reflexion"


class ApprovalRequiredError(Exception):
    """Raised by AgentHarness when a tool call requires human approval."""

    def __init__(
        self,
        *,
        call_id: str,
        tool: str,
        operation: str,
        effect: ToolEffect,
        arguments: Mapping[str, Any],
        checkpoint_payload_id: PayloadId,
    ) -> None:
        super().__init__(
            f"Tool call '{tool}.{operation}' (call_id={call_id}, effect={effect.value}) requires human approval."
        )
        self.call_id = call_id
        self.tool = tool
        self.operation = operation
        self.effect = effect
        self.arguments = dict(arguments)
        self.checkpoint_payload_id = checkpoint_payload_id


class HarnessStopReason(StrEnum):
    succeeded = "succeeded"
    max_steps_exceeded = "max_steps_exceeded"
    max_tool_calls_exceeded = "max_tool_calls_exceeded"
    max_tokens_exceeded = "max_tokens_exceeded"
    token_budget_exceeded = "token_budget_exceeded"
    policy_denied = "policy_denied"
    tool_failed = "tool_failed"
    output_schema_violation = "output_schema_violation"
    context_overflow = "context_overflow"
    internal_error = "internal_error"


class HarnessConfig(StrictModel):
    max_steps: StrictInt = Field(default=30, ge=1, le=MAX_HARNESS_STEPS)
    max_tool_calls: StrictInt = Field(default=60, ge=1, le=MAX_TOOL_CALLS_PER_RUN)
    max_total_tokens: StrictInt = Field(default=500_000, ge=1)
    max_policy_denials: StrictInt = Field(default=MAX_POLICY_DENIALS, ge=1, le=20)
    tool_timeout_seconds: StrictFiniteFloat = Field(default=10.0, gt=0.0, le=300.0)
    max_observation_bytes: StrictInt = Field(default=MAX_OBSERVATION_BYTES, ge=256)
    enforce_approval: bool = False
    approval_mode: ApprovalPolicyMode = ApprovalPolicyMode.strict
    allow_ask_human: bool = False
    allow_skill_learning: bool = False
    allow_spawn_subagents: bool = False
    reasoning_mode: ReasoningMode = ReasoningMode.reflexion
    detect_repetitions: bool = True
    include_action_ledger: bool = True


class Observation(StrictModel):
    call_id: str
    tool: SpecId
    operation: str
    success: bool
    data: JsonData = None
    error: StructuredError | None = None
    is_truncated: bool = False
    size_bytes: StrictInt = Field(default=0, ge=0)
    payload_id: str | None = None