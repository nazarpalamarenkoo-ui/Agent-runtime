import httpx
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.errors import (
    map_http_error,
    map_http_status_to_error_code,
    map_transport_error,
    parse_retry_after,
)


def test_http_status_mapping() -> None:
    # 4xx bad requests
    assert map_http_status_to_error_code(400) == ErrorCode.llm_bad_request
    assert map_http_status_to_error_code(404) == ErrorCode.llm_bad_request
    assert map_http_status_to_error_code(413) == ErrorCode.llm_bad_request
    assert map_http_status_to_error_code(422) == ErrorCode.llm_bad_request

    # Auth & permissions
    assert map_http_status_to_error_code(401) == ErrorCode.llm_auth_error
    assert map_http_status_to_error_code(403) == ErrorCode.llm_forbidden

    # Timeouts & rate limits
    assert map_http_status_to_error_code(408) == ErrorCode.llm_timeout
    assert map_http_status_to_error_code(429) == ErrorCode.llm_rate_limit

    # Server errors (transient provider failures)
    assert map_http_status_to_error_code(500) == ErrorCode.llm_unavailable
    assert map_http_status_to_error_code(502) == ErrorCode.llm_unavailable
    assert map_http_status_to_error_code(503) == ErrorCode.llm_unavailable
    assert map_http_status_to_error_code(504) == ErrorCode.llm_timeout


def test_parse_retry_after() -> None:
    assert parse_retry_after("5.5") == 5.5
    assert parse_retry_after("invalid") is None
    assert parse_retry_after(None) is None
    assert parse_retry_after("999999999") == 3600.0


def test_map_http_error_parses_openai_json() -> None:
    body = '{"error": {"message": "Rate limit reached", "type": "rate_limit_error"}}'
    err = map_http_error(429, body, headers={"Retry-After": "10"})
    assert err.code == ErrorCode.llm_rate_limit
    assert "Rate limit reached" in err.message
    assert err.retry_after == 10.0


def test_map_http_error_quota_exceeded_is_forbidden_non_retryable() -> None:
    body = '{"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}'
    err = map_http_error(429, body, headers={"Retry-After": "10"})
    assert err.code == ErrorCode.llm_forbidden
    assert err.retry_after is None


def test_map_transport_error() -> None:
    assert map_transport_error(httpx.ConnectTimeout("t/o")).code == ErrorCode.llm_timeout
    assert map_transport_error(httpx.TooManyRedirects("redir")).code == ErrorCode.policy_denied
    assert map_transport_error(httpx.ConnectError("conn")).code == ErrorCode.llm_unavailable