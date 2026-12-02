import logging
from agent_runtime.common.secrets import (
    DictSecretStore,
    RedactingLoggingFilter,
    Secret,
    SecretEntry,
)


def test_secret_masked_representation() -> None:
    s = Secret("sk-secret-12345")
    assert repr(s) == "Secret('**********')"
    assert str(s) == "**********"
    assert "sk-secret-12345" not in repr(s)
    assert s.get_secret_value() == "sk-secret-12345"


def test_secret_entry_host_validation() -> None:
    entry = SecretEntry(
        secret=Secret("key_val"),
        allowed_hosts=frozenset({"api.openai.com", "LOCALHOST"}),
    )
    assert entry.is_host_allowed("api.openai.com")
    assert entry.is_host_allowed("localhost")
    assert not entry.is_host_allowed("attacker.com")


def test_dict_secret_store() -> None:
    store = DictSecretStore({
        "openai_key": ("sk-123", ["api.openai.com"]),
    })
    entry = store.get_secret("openai_key")
    assert entry is not None
    assert entry.secret.get_secret_value() == "sk-123"
    assert entry.is_host_allowed("api.openai.com")


def test_redacting_logging_filter() -> None:
    logger = logging.getLogger("test_redact")
    logger.addFilter(RedactingLoggingFilter())

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="test.py",
        lineno=1,
        msg="Connecting with Bearer my_secret_token_123456",
        args=(),
        exc_info=None,
    )
    filt = RedactingLoggingFilter()
    filt.filter(record)
    assert "my_secret_token_123456" not in record.msg
    assert "Bearer [REDACTED]" in record.msg