import email.utils
import json
import re
import time
from collections.abc import Mapping
from typing import Any

import httpx

from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.contracts import LLMError


def map_http_status_to_error_code(status_code: int) -> ErrorCode:
    match status_code:
        case 400:
            return ErrorCode.llm_bad_request
        case 401:
            return ErrorCode.llm_auth_error
        case 403:
            return ErrorCode.llm_forbidden
        case 408:
            return ErrorCode.llm_timeout
        case 429:
            return ErrorCode.llm_rate_limit
        case 500 | 502 | 503:
            return ErrorCode.llm_unavailable
        case 504:
            return ErrorCode.llm_timeout
        case _ if 300 <= status_code < 400:
            return ErrorCode.policy_denied
        case _ if 400 <= status_code < 500:
            return ErrorCode.llm_bad_request
        case _ if status_code >= 500:
            return ErrorCode.llm_unavailable
        case _:
            return ErrorCode.internal_error


def parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    val = header_val.strip()

    try:
        sec = float(val)
        return min(3600.0, max(0.0, sec))
    except ValueError:
        pass

    try:
        parsed_time = email.utils.parsedate_to_datetime(val)
        diff = parsed_time.timestamp() - time.time()
        return min(3600.0, max(0.0, diff))
    except Exception:
        return None


def map_http_error(
    status_code: int,
    response_body: str | bytes | Mapping[str, Any] | None,
    headers: Mapping[str, str] | None = None,
) -> LLMError:
    code = map_http_status_to_error_code(status_code)
    msg = f"HTTP {status_code}"
    retry_after: float | None = None
    details: dict[str, Any] = {}

    if headers:
        for k, v in headers.items():
            if k.lower() == "retry-after":
                retry_after = parse_retry_after(v)
                break

    if response_body:
        try:
            data = json.loads(response_body) if isinstance(response_body, str | bytes) else response_body
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                data = data[0]
            if isinstance(data, dict) and "error" in data:
                err_obj = data["error"]
                if isinstance(err_obj, dict):
                    err_msg = err_obj.get("message")
                    failed_generation = err_obj.get("failed_generation")
                    if isinstance(failed_generation, str) and failed_generation.strip():
                        details["failed_generation"] = redact_sensitive_text(failed_generation.strip()[:1200])
                    details["provider_error_type"] = str(err_obj.get("type") or "")[:100]
                    err_code = err_obj.get("code")
                    err_type = err_obj.get("type")
                    msg = f"HTTP {status_code}: {err_msg or err_type or msg}"

                    # Quota exhausted -> forbidden
                    if status_code == 429 and (err_code == "insufficient_quota" or "quota" in str(err_msg).lower()):
                        code = ErrorCode.llm_forbidden
                        retry_after = None

                    msg_lower = str(err_msg).lower()

                    # Context overflow
                    if status_code == 400 and (
                        "context_length_exceeded" in msg_lower
                        or "context length" in msg_lower
                        or "maximum context length" in msg_lower
                        or "too many tokens" in msg_lower
                    ):
                        code = ErrorCode.context_overflow
                        retry_after = None

                    # Groq tool_call validation errors are retryable model output errors, not client bugs
                    if status_code == 400 and (
                        "failed to generate json" in msg_lower
                        or "invalid json generated" in msg_lower
                        or "tool call validation failed" in msg_lower
                        or "failed to parse tool call arguments" in msg_lower
                        or "tool_use_failed" in msg_lower
                        or "failed to call a function" in msg_lower
                        or "attempted to call tool" in msg_lower
                    ):
                        code = ErrorCode.llm_invalid_output

                    # Parse retry delay from Groq error message
                    m_min_sec = re.search(r"try again in\s+(?:(\d+)m)?([\d\.]+)s", msg_lower)
                    m_ms = re.search(r"try again in\s+([\d\.]+)ms", msg_lower)
                    parsed_from_text: float | None = None
                    if m_ms:
                        parsed_from_text = float(m_ms.group(1)) / 1000.0 + 1.0
                    elif m_min_sec:
                        mins = float(m_min_sec.group(1)) if m_min_sec.group(1) else 0.0
                        secs = float(m_min_sec.group(2))
                        parsed_from_text = mins * 60.0 + secs + 1.5

                    if parsed_from_text is not None:
                        retry_after = max(retry_after or 0.0, min(180.0, parsed_from_text))

                    if status_code == 413 and "tokens per minute" in msg_lower:
                        code = ErrorCode.llm_rate_limit

                elif isinstance(err_obj, str):
                    msg = f"HTTP {status_code}: {err_obj}"
        except Exception:
            text = response_body if isinstance(response_body, str) else str(response_body)
            msg = f"HTTP {status_code}: {text[:200]}"

    return LLMError(code=code, message=msg, retry_after=retry_after, details=details or None)


def map_transport_error(exc: Exception) -> LLMError:
    if isinstance(exc, httpx.TimeoutException):
        return LLMError(code=ErrorCode.llm_timeout, message=f"LLM request timed out: {exc}")
    if isinstance(exc, httpx.TooManyRedirects):
        return LLMError(code=ErrorCode.policy_denied, message=f"HTTP redirect loop / policy denied: {exc}")
    if isinstance(exc, httpx.NetworkError):
        return LLMError(code=ErrorCode.llm_unavailable, message=f"LLM network connection failure: {exc}")
    return LLMError(code=ErrorCode.internal_error, message=f"HTTP transport failure: {exc}")
