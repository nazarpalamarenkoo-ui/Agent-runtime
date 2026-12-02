from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from agent_runtime.common.ids import CallId, PayloadId, RunId
from agent_runtime.contracts.agent import OperationName
from agent_runtime.contracts.base import (
    SpecId,
    StrictInt,
    StrictModel,
    UtcDatetime,
)
from agent_runtime.contracts.errors import StructuredError


class ToolEffect(StrEnum):

    read = "read"
    write = "write"
    destructive = "destructive"


class ToolCallStatus(StrEnum):

    intent = "intent"
    succeeded = "succeeded"
    failed = "failed"
    abandoned = "abandoned"


class ToolCallRecord(StrictModel):

    call_id: CallId
    run_id: RunId
    node_id: SpecId
    iteration: StrictInt = Field(ge=1)
    attempt: StrictInt = Field(ge=1)
    tool: SpecId
    operation: OperationName
    effect: ToolEffect
    status: ToolCallStatus
    intent_at: UtcDatetime | None = Field(default=None)
    finished_at: UtcDatetime | None = Field(default=None)
    args_payload_id: PayloadId | None = Field(default=None)
    result_payload_id: PayloadId | None = Field(default=None)
    error: StructuredError | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.status == ToolCallStatus.intent:
            if self.finished_at is not None:
                raise ValueError("Tool call with status 'intent' must not have finished_at")
            if self.error is not None:
                raise ValueError("Tool call with status 'intent' must not have error")
            if self.result_payload_id is not None:
                raise ValueError("Tool call with status 'intent' must not have result_payload_id")

        if self.status in (ToolCallStatus.succeeded, ToolCallStatus.failed, ToolCallStatus.abandoned):
            if self.finished_at is None:
                raise ValueError(
                    f"Tool call with terminal status '{self.status.value}' must have finished_at set"
                )

        if self.status == ToolCallStatus.succeeded and self.error is not None:
            raise ValueError("Tool call with status 'succeeded' cannot have an error")

        if self.effect == ToolEffect.read:
            if self.intent_at is not None:
                raise ValueError(
                    "intent_at must be None for 'read' effect: intent logging applies only to write/destructive"
                )
            if self.status == ToolCallStatus.intent:
                raise ValueError("Tool call with 'read' effect cannot have 'intent' status")
        else:
            if self.intent_at is None:
                raise ValueError(
                    f"intent_at is required for tool calls with '{self.effect.value}' effect"
                )
                
        if self.intent_at is not None and self.finished_at is not None:
            if self.finished_at < self.intent_at:
                raise ValueError(
                    f"finished_at ({self.finished_at}) cannot be earlier than intent_at ({self.intent_at})"
                )

        return self