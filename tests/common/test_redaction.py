from agent_runtime.common.redaction import (
    redact_json_data,
    redact_sensitive_text,
)


def test_redact_bearer_and_basic_auth() -> None:
    """Ensure HTTP Bearer and Basic authentication headers are redacted."""
    raw = "Headers: Authorization: Bearer eyJhbGciOi.token.sig, Basic dXNlcjpwYXNz"
    redacted = redact_sensitive_text(raw)

    # RedactedText is a NewType of str; instance check must check str
    assert isinstance(redacted, str)
    assert "Bearer [REDACTED]" in redacted
    assert "Basic [REDACTED]" in redacted
    assert "eyJhbGciOi.token.sig" not in redacted
    assert "dXNlcjpwYXNz" not in redacted


def test_redact_api_keys_and_tokens() -> None:
    """Ensure OpenAI, Anthropic, GitHub, AWS, and JWT tokens are redacted."""
    samples = [
        ("sk-proj-1234567890abcdef12345678", "[REDACTED_API_KEY]"),
        ("sk-ant-api03-abcdefghijklmn12345678", "[REDACTED_API_KEY]"),
        ("ghp_123456789012345678901234567890123456", "[REDACTED_GITHUB_TOKEN]"),
        ("AKIAIOSFODNN7EXAMPLE", "[REDACTED_AWS_KEY]"),
        ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.secret_sig", "[REDACTED_JWT]"),
    ]
    for raw_token, expected in samples:
        text = f"Payload log: {raw_token} output"
        result = redact_sensitive_text(text)
        assert expected in result
        assert raw_token not in result


def test_redact_key_value_pairs() -> None:
    """Ensure common key-value credential assignments are redacted."""
    raw = 'api_key="secret_api_123" password: my_password_456 token=secret_tok_789'
    result = redact_sensitive_text(raw)

    assert 'api_key="[REDACTED]"' in result
    assert "password: [REDACTED]" in result
    assert "token=[REDACTED]" in result
    assert "secret_api_123" not in result
    assert "my_password_456" not in result


def test_redact_json_data_recursive() -> None:
    """Ensure nested dictionaries and lists have sensitive strings redacted."""
    nested = {
        "endpoint": "https://api.openai.com",
        "auth": {"token": "Bearer token_abc"},
        "details": [
            {"api_key": "sk-proj-1234567890abcdef12345678"},
            "password: plain_password",
            100,
            True,
            None,
        ],
    }

    sanitized = redact_json_data(nested)
    assert sanitized["auth"]["token"] == "Bearer [REDACTED]"
    assert sanitized["details"][0]["api_key"] == "[REDACTED_API_KEY]"
    assert sanitized["details"][1] == "password: [REDACTED]"
    assert sanitized["details"][2] == 100
    assert sanitized["details"][3] is True
    assert sanitized["details"][4] is None