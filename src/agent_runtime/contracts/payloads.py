from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from agent_runtime.common.ids import PayloadId, RunId
from agent_runtime.contracts.base import JsonData, StrictModel, UtcDatetime


class PayloadKind(StrEnum):
    llm_prompt = "llm_prompt"
    llm_response = "llm_response"
    tool_args = "tool_args"
    tool_result = "tool_result"


class PayloadRecord(StrictModel):

    payload_id: PayloadId
    run_id: RunId
    kind: PayloadKind
    content: JsonData
    created_at: UtcDatetime
    expires_at: UtcDatetime | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_expiry_order(self) -> Self:
        if self.expires_at is not None and self.expires_at < self.created_at:
            raise ValueError(
                f"expires_at ({self.expires_at}) cannot be earlier than created_at ({self.created_at})"
            )
        return self