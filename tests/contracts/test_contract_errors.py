from typing import cast

import pytest
from pydantic import ValidationError

from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.errors import (
    DEFAULT_RETRYABLE,
    MAX_ERROR_DETAILS_BYTES,
    MAX_ERROR_MESSAGE_LENGTH,
    ErrorCode,
    StructuredError,
    create_structured_error,
)


def test_default_retryable_table_covers_all_error_codes() -> None:
    """Critical test: verify that DEFAULT_RETRYABLE defines a value for every ErrorCode."""
    all_codes = set(ErrorCode)
    covered_codes = set(DEFAULT_RETRYABLE.keys())

    missing = all_codes - covered_codes
    extra = covered_codes - all_codes

    assert not missing, f"DEFAULT_RETRYABLE is missing error codes: {missing}"
    assert not extra, f"DEFAULT_RETRYABLE contains unexpected keys: {extra}"


def test_error_code_format_is_lower_snake_case() -> None:
    """Verify that all ErrorCode values are in lower_snake_case (documented deviation)."""
    for code in ErrorCode:
        assert code.value == code.value.lower()
        assert "-" not in code.value
        assert " " not in code.value


def test_factory_uses_default_retryable() -> None:
    """Verify factory assigns retryable flag from DEFAULT_RETRYABLE by default."""
    err_rate_limit = create_structured_error(
        code=ErrorCode.llm_rate_limit,
        message="Rate limit hit on model endpoint",
    )
    assert err_rate_limit.retryable is True

    err_auth = create_structured_error(
        code=ErrorCode.llm_auth_error,
        message="Invalid API token",
    )
    assert err_auth.retryable is False

    err_forbidden = create_structured_error(
        code=ErrorCode.llm_forbidden,
        message="Access forbidden to requested model",
    )
    assert err_forbidden.retryable is False


def test_factory_allows_retryable_override() -> None:
    """Verify caller can explicitly override retryability when creating an error."""
    err = create_structured_error(
        code=ErrorCode.tool_failed,
        message="Transient network glitch in tool call",
        retryable=True,
    )
    assert err.retryable is True


def test_factory_redacts_message_and_details() -> None:
    """Ensure sensitive credentials in details and message are redacted prior to instantiation."""
    raw_details = {
        "auth_header": "Bearer secret_jwt_token_123",
        "api_key": "sk-proj-1234567890abcdef12345678",
        "params": ["ok", "password: confidential_pw"],
    }

    err = create_structured_error(
        code=ErrorCode.llm_auth_error,
        message="Failed auth using Bearer leaked_bearer_token",
        details=raw_details,
    )

    assert "leaked_bearer_token" not in err.message
    assert "Bearer [REDACTED]" in err.message

    assert err.details is not None
    assert isinstance(err.details, dict)
    assert err.details["auth_header"] == "Bearer [REDACTED]"
    assert err.details["api_key"] == "[REDACTED_API_KEY]"

    params = err.details["params"]
    assert isinstance(params, list)
    assert params[1] == "password: [REDACTED]"


def test_message_length_limit() -> None:
    """Verify error message must be non-empty and at most 500 characters."""
    valid_message = "x" * MAX_ERROR_MESSAGE_LENGTH
    err = create_structured_error(ErrorCode.internal_error, valid_message)
    assert len(err.message) == MAX_ERROR_MESSAGE_LENGTH
    with pytest.raises(ValidationError):
        StructuredError(
            code=ErrorCode.internal_error,
            message="x" * (MAX_ERROR_MESSAGE_LENGTH + 1),
            retryable=False,
        )

    truncated_err = create_structured_error(ErrorCode.internal_error, "x" * (MAX_ERROR_MESSAGE_LENGTH + 10))
    assert len(truncated_err.message) == MAX_ERROR_MESSAGE_LENGTH
    assert truncated_err.message.endswith("... [truncated]")


def test_details_serialized_size_limit() -> None:
    """Verify serialized JSON size limit (~8 KB) for details."""
    small_details = cast(JsonData, {"info": "x" * 1024})
    err = create_structured_error(ErrorCode.internal_error, "Failed", details=small_details)
    assert err.details is not None

    huge_details = cast(JsonData, {"payload": "x" * (MAX_ERROR_DETAILS_BYTES + 10)})
    with pytest.raises(ValidationError) as exc:
        create_structured_error(ErrorCode.internal_error, "Failed", details=huge_details)
    assert "exceeds" in str(exc.value)