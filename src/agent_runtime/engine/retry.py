from dataclasses import dataclass
from datetime import datetime, timedelta

from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import RetryPolicy

NON_RETRYABLE_CODES: frozenset[ErrorCode] = frozenset({
    ErrorCode.token_budget_exceeded,
    ErrorCode.context_overflow,
    ErrorCode.policy_denied,
    ErrorCode.output_too_large,
    ErrorCode.back_edge_exhausted,
    ErrorCode.max_iterations_exceeded,
    ErrorCode.output_schema_violation,
    ErrorCode.unsupported_feature,
})


@dataclass(frozen=True, slots=True)
class RetryDecision:
    should_retry: bool
    retry_at: datetime | None = None
    delay_seconds: float = 0.0


def calculate_retry(
    policy: RetryPolicy | None,
    attempt: int,
    error: StructuredError,
    now: datetime,
    *,
    retry_after: float | None = None,
) -> RetryDecision:

    if error.code in NON_RETRYABLE_CODES:
        return RetryDecision(should_retry=False)

    if not error.retryable or policy is None:
        return RetryDecision(should_retry=False)

    if attempt >= policy.max_attempts:
        return RetryDecision(should_retry=False)

    power = max(0, attempt - 1)
    if power > 30:
        multiplier = float("inf")
    else:
        try:
            multiplier = float(policy.backoff_multiplier**power)
        except OverflowError:
            multiplier = float("inf")

    computed_delay = (
        policy.delay_seconds * multiplier
        if multiplier != float("inf")
        else policy.max_delay_seconds
    )
    effective_delay = min(computed_delay, float(policy.max_delay_seconds))

    if retry_after is not None and retry_after > 0:
        effective_delay = max(effective_delay, retry_after)

    safe_delay = max(0.001, effective_delay)
    retry_at = now + timedelta(seconds=safe_delay)

    return RetryDecision(
        should_retry=True,
        retry_at=retry_at,
        delay_seconds=safe_delay,
    )