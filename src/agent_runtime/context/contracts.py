from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from agent_runtime.contracts.base import (
    SpecId,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
)
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.llm.contracts import ChatMessage

DEFAULT_MAX_EVIDENCE_RATIO: Final[float] = 0.33


class ContextOverflowError(Exception):
    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.message)
        self.error = error


class ReactionKind(StrEnum):
    tool_result = "tool_result"
    policy_denied = "policy_denied"
    schema_violation = "schema_violation"


class TurnReaction(StrictModel):
    call_id: str | None = None
    kind: ReactionKind = ReactionKind.tool_result
    tool_name: str | None = None
    content: str
    is_error: bool = False
    is_truncated: bool = False
    payload_id: str | None = None


class Turn(StrictModel):
    step: StrictInt = Field(ge=1)
    assistant_message: ChatMessage
    reactions: tuple[TurnReaction, ...] = Field(default=())

    @model_validator(mode="after")
    def _validate_tool_call_pairing(self) -> Self:
        expected_call_ids = [tc.id for tc in self.assistant_message.tool_calls]
        if expected_call_ids:
            actual_call_ids = [r.call_id for r in self.reactions if r.call_id is not None]
            missing = set(expected_call_ids) - set(actual_call_ids)
            if missing:
                raise ValueError(f"Orphaned tool_calls detected in Turn: missing reactions for {sorted(missing)}")
            extras = set(actual_call_ids) - set(expected_call_ids)
            if extras:
                raise ValueError(f"Unmatched reactions with call_id not in assistant tool_calls: {sorted(extras)}")
        return self


class EvidenceItem(StrictModel):
    id: SpecId
    source: str
    content: str
    priority: StrictInt = 0


class ContextBudgetConfig(StrictModel):
    context_window: StrictInt = Field(ge=1024)
    reserved_response_tokens: StrictInt = Field(ge=1)
    safety_margin_ratio: StrictFiniteFloat = Field(default=0.1, ge=0.0, le=0.5)
    max_evidence_ratio: StrictFiniteFloat = Field(default=DEFAULT_MAX_EVIDENCE_RATIO, gt=0.0, le=0.8)


class ContextUsageReport(StrictModel):
    algorithm_version: Literal["v0"] = "v0"
    context_window: StrictInt
    available_budget: StrictInt
    system_tokens: StrictInt
    task_tokens: StrictInt
    evidence_tokens: StrictInt
    history_tokens: StrictInt
    tool_definitions_tokens: StrictInt
    total_estimated_tokens: StrictInt
    turns_compressed_count: StrictInt = 0
    turns_dropped_count: StrictInt = 0
    dropped_evidence_ids: tuple[str, ...] = ()


class CompiledContext(StrictModel):
    messages: tuple[ChatMessage, ...]
    report: ContextUsageReport