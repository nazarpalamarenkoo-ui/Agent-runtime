import json
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Final, Self, Any

from pydantic import Field, StringConstraints, field_validator

from agent_runtime.common.redaction import redact_json_data, redact_sensitive_text
from agent_runtime.contracts.base import JsonData, StrictModel

MAX_ERROR_MESSAGE_LENGTH: Final[int] = 500
MAX_ERROR_DETAILS_BYTES: Final[int] = 8 * 1024


class ErrorCode(StrEnum):
    llm_bad_request = "llm_bad_request"
    llm_rate_limit = "llm_rate_limit"
    llm_timeout = "llm_timeout"
    llm_unavailable = "llm_unavailable"
    llm_auth_error = "llm_auth_error"
    llm_forbidden = "llm_forbidden"
    llm_invalid_output = "llm_invalid_output"
    output_schema_violation = "output_schema_violation"
    node_timeout = "node_timeout"
    back_edge_exhausted = "back_edge_exhausted"
    max_iterations_exceeded = "max_iterations_exceeded"
    token_budget_exceeded = "token_budget_exceeded"
    tool_failed = "tool_failed"
    policy_denied = "policy_denied"
    unsupported_feature = "unsupported_feature"
    output_too_large = "output_too_large"
    context_overflow = "context_overflow"
    recovery_failed = "recovery_failed"
    internal_error = "internal_error"


DEFAULT_RETRYABLE: Final[Mapping[ErrorCode, bool]] = MappingProxyType({
    ErrorCode.llm_bad_request: False,
    ErrorCode.llm_rate_limit: True,
    ErrorCode.llm_timeout: True,
    ErrorCode.llm_unavailable: True,
    ErrorCode.llm_auth_error: False,
    ErrorCode.llm_forbidden: False,
    ErrorCode.llm_invalid_output: True,
    ErrorCode.output_schema_violation: False,
    ErrorCode.node_timeout: False,
    ErrorCode.back_edge_exhausted: False,
    ErrorCode.max_iterations_exceeded: False,
    ErrorCode.token_budget_exceeded: False,
    ErrorCode.tool_failed: False,
    ErrorCode.policy_denied: False,
    ErrorCode.unsupported_feature: False,
    ErrorCode.output_too_large: False,
    ErrorCode.context_overflow: False,
    ErrorCode.recovery_failed: False,
    ErrorCode.internal_error: False,
})


class StructuredError(StrictModel):
    code: ErrorCode
    message: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=MAX_ERROR_MESSAGE_LENGTH,
        ),
    ]
    retryable: bool
    details: JsonData | None = Field(default=None)

    @field_validator("details", mode="after")
    @classmethod
    def _validate_details_serialized_size(cls, v: JsonData | None) -> JsonData | None:
        if v is not None:
            raw = json.dumps(v, ensure_ascii=False)
            size_bytes = len(raw.encode("utf-8"))
            if size_bytes > MAX_ERROR_DETAILS_BYTES:
                raise ValueError(
                    f"Error details serialized size ({size_bytes} bytes) exceeds "
                    f"the maximum limit of {MAX_ERROR_DETAILS_BYTES} bytes"
                )
        return v

    @classmethod
    def create(
        cls,
        code: ErrorCode,
        message: str,
        *,
        details: Any = None,
        retryable: bool | None = None,
    ) -> Self:
        effective_retryable = DEFAULT_RETRYABLE[code] if retryable is None else retryable
        safe_message = str(redact_sensitive_text(message)).strip()
        if not safe_message:
            safe_message = "Unknown error"

        if len(safe_message) > MAX_ERROR_MESSAGE_LENGTH:
            suffix = "... [truncated]"
            safe_message = safe_message[: MAX_ERROR_MESSAGE_LENGTH - len(suffix)] + suffix

        safe_details = redact_json_data(details) if details is not None else None

        return cls(
            code=code,
            message=safe_message,
            retryable=effective_retryable,
            details=safe_details,
        )


def create_structured_error(
    code: ErrorCode,
    message: str,
    *,
    details: Any = None,
    retryable: bool | None = None,
) -> StructuredError:
    return StructuredError.create(
        code=code,
        message=message,
        details=details,
        retryable=retryable,
    )