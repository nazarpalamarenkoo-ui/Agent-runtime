from datetime import UTC, datetime, timedelta
import pytest

from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import RetryPolicy
from agent_runtime.engine.retry import NON_RETRYABLE_CODES, calculate_retry


def test_calculate_retry_standard_exponential_backoff():
    policy = RetryPolicy(
        max_attempts=4,
        delay_seconds=1.0,
        backoff_multiplier=2.0,
        max_delay_seconds=10.0,
    )
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=UTC)
    error = StructuredError.create(
        code=ErrorCode.llm_rate_limit,
        message="Too many requests",
        retryable=True,
    )

    # Attempt 1 -> retry_at = now + 1.0s
    d1 = calculate_retry(policy, attempt=1, error=error, now=now)
    assert d1.should_retry is True
    assert d1.delay_seconds == pytest.approx(1.0)
    assert d1.retry_at == now + timedelta(seconds=1.0)

    # Attempt 2 -> retry_at = now + 2.0s
    d2 = calculate_retry(policy, attempt=2, error=error, now=now)
    assert d2.should_retry is True
    assert d2.delay_seconds == pytest.approx(2.0)

    # Attempt 3 -> retry_at = now + 4.0s
    d3 = calculate_retry(policy, attempt=3, error=error, now=now)
    assert d3.should_retry is True
    assert d3.delay_seconds == pytest.approx(4.0)

    # Attempt 4 -> max_attempts reached, no retry
    d4 = calculate_retry(policy, attempt=4, error=error, now=now)
    assert d4.should_retry is False


def test_budget_and_policy_errors_strictly_non_retryable():
    policy = RetryPolicy(max_attempts=10, delay_seconds=1.0)
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=UTC)

    critical_codes = [
        ErrorCode.token_budget_exceeded,
        ErrorCode.context_overflow,
        ErrorCode.policy_denied,
        ErrorCode.output_too_large,
        ErrorCode.max_iterations_exceeded,
        ErrorCode.output_schema_violation,
        ErrorCode.unsupported_feature,
        ErrorCode.back_edge_exhausted,
    ]

    for code in critical_codes:
        # Even if error object forces retryable=True
        error = StructuredError.create(code=code, message=f"Fatal {code}", retryable=True)
        decision = calculate_retry(policy, attempt=1, error=error, now=now)
        assert decision.should_retry is False, f"Code {code} must NEVER be retried!"