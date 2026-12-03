import pytest
import respx
from httpx import Response

from agent_runtime.common.secrets import Secret
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.contracts import LLMError, LLMRequest
from agent_runtime.llm.openai_compat import OpenAICompatAdapter


@pytest.mark.asyncio
async def test_security_rejects_unallowed_host() -> None:
    with pytest.raises(LLMError) as exc:
        OpenAICompatAdapter(
            base_url="https://evil-attacker.com/v1",
            secret=Secret("sk-123"),
            allowed_hosts=frozenset({"api.openai.com"}),
        )
    assert exc.value.code == ErrorCode.policy_denied
    assert "not in the secret's allowed_hosts" in exc.value.message


@pytest.mark.asyncio
async def test_security_rejects_insecure_http_on_external_host() -> None:
    with pytest.raises(LLMError) as exc:
        OpenAICompatAdapter(
            base_url="http://api.openai.com/v1",
            secret=Secret("sk-123"),
            allowed_hosts=frozenset({"api.openai.com"}),
        )
    assert exc.value.code == ErrorCode.policy_denied
    assert "Insecure scheme 'http' is forbidden" in exc.value.message


@pytest.mark.asyncio
async def test_security_allows_http_on_localhost() -> None:
    adapter = OpenAICompatAdapter(
        base_url="http://localhost:8000/v1",
        secret=Secret("sk-local"),
        allowed_hosts=frozenset({"localhost"}),
    )
    assert adapter.clean_base_url == "http://localhost:8000/v1"


@pytest.mark.asyncio
async def test_security_rejects_embedded_userinfo() -> None:
    with pytest.raises(LLMError) as exc:
        OpenAICompatAdapter(
            base_url="https://user:pass@api.openai.com/v1",
            secret=Secret("sk-123"),
            allowed_hosts=frozenset({"api.openai.com"}),
        )
    assert exc.value.code == ErrorCode.policy_denied
    assert "user credentials" in exc.value.message


@pytest.mark.asyncio
@respx.mock
async def test_openai_compat_happy_path_with_respx() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "choices": [{"message": {"content": '{"summary": "ok"}'}}],
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )
    )

    adapter = OpenAICompatAdapter(
        base_url="https://api.openai.com/v1",
        secret=Secret("sk-valid-key-999"),
        allowed_hosts=frozenset({"api.openai.com"}),
    )

    req = LLMRequest.from_prompt("hello", model="gpt-4o", system_prompt="be helpful")
    resp = await adapter.generate(req)

    assert resp.content == '{"summary": "ok"}'
    assert resp.usage["total_tokens"] == 15


@pytest.mark.asyncio
@respx.mock
async def test_openai_compat_redirect_rejected() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(302, headers={"Location": "https://attacker.com/sink"})
    )

    adapter = OpenAICompatAdapter(
        base_url="https://api.openai.com/v1",
        secret=Secret("sk-valid"),
        allowed_hosts=frozenset({"api.openai.com"}),
    )

    with pytest.raises(LLMError) as exc:
        await adapter.generate(LLMRequest.from_prompt("hi", model="gpt-4o"))

    assert exc.value.code == ErrorCode.policy_denied


@pytest.mark.asyncio
@respx.mock
async def test_openai_compat_status_error_mappings_and_no_secret_leaks(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("agent_runtime.llm.openai_compat.asyncio.sleep", _no_sleep)
    secret_value = "sk-super-secret-key-12345678"
    adapter = OpenAICompatAdapter(
        base_url="https://api.openai.com/v1",
        secret=Secret(secret_value),
        allowed_hosts=frozenset({"api.openai.com"}),
    )
    req = LLMRequest.from_prompt("test", model="gpt-4o")

    # 1. 401 Unauthorized
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(401, json={"error": {"message": "Invalid API key"}})
    )
    with pytest.raises(LLMError) as exc_401:
        await adapter.generate(req)
    assert exc_401.value.code == ErrorCode.llm_auth_error
    assert secret_value not in exc_401.value.message

    # 2. 403 Forbidden
    respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=Response(403, text="Forbidden"))
    with pytest.raises(LLMError) as exc_403:
        await adapter.generate(req)
    assert exc_403.value.code == ErrorCode.llm_forbidden

    # 3. 429 Rate Limit with Retry-After
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(429, headers={"Retry-After": "30"}, json={"error": {"code": "rate_limit_exceeded"}})
    )
    with pytest.raises(LLMError) as exc_429:
        await adapter.generate(req)
    assert exc_429.value.code == ErrorCode.llm_rate_limit
    assert exc_429.value.retry_after == 30.0

    # 4. 429 Quota Exceeded (non-retryable!)
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(429, json={"error": {"code": "insufficient_quota", "message": "You exceeded your quota."}})
    )
    with pytest.raises(LLMError) as exc_quota:
        await adapter.generate(req)
    assert exc_quota.value.code == ErrorCode.llm_forbidden
    assert exc_quota.value.retry_after is None

    respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=Response(500, text="Internal Server Error"))
    with pytest.raises(LLMError) as exc_500:
        await adapter.generate(req)
    assert exc_500.value.code == ErrorCode.llm_unavailable

    respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=Response(200, json={"choices": []}))
    with pytest.raises(LLMError) as exc_choices:
        await adapter.generate(req)
    assert exc_choices.value.code == ErrorCode.llm_invalid_output

    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": None})
    )
    resp = await adapter.generate(req)
    assert resp.content == "ok"
    assert resp.usage["total_tokens"] == 0

    assert secret_value not in caplog.text


@pytest.mark.asyncio
@respx.mock
async def test_openai_compat_response_size_limit_stream_abort() -> None:
    """Stream aborts with llm_invalid_output when response exceeds max_response_bytes."""
    adapter = OpenAICompatAdapter(
        base_url="https://api.openai.com/v1",
        secret=Secret("sk-valid"),
        allowed_hosts=frozenset({"api.openai.com"}),
        max_response_bytes=1000,  
    )

    huge_payload = '{"choices": [{"message": {"content": "' + ("A" * 5000) + '"}}]}'
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(200, text=huge_payload)
    )

    with pytest.raises(LLMError) as exc:
        await adapter.generate(LLMRequest.from_prompt("test", model="gpt-4o"))

    assert exc.value.code == ErrorCode.llm_invalid_output
    assert "exceeds limit" in exc.value.message