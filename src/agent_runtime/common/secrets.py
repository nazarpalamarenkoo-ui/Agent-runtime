import hmac
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from agent_runtime.common.redaction import redact_sensitive_text


class Secret:
    def __init__(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("Secret value must be a string")
        if not value:
            raise ValueError("Secret value cannot be empty")
        self._value = value

    def get_secret_value(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret('**********')"

    def __str__(self) -> str:
        return "**********"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Secret):
            return hmac.compare_digest(self._value, other._value)
        return False

    def __hash__(self) -> int:
        return hash(self._value)


@dataclass(frozen=True, slots=True)
class SecretEntry:
    secret: Secret
    allowed_hosts: frozenset[str]

    def __post_init__(self) -> None:
        normalized = frozenset(h.lower().strip() for h in self.allowed_hosts if h.strip())
        object.__setattr__(self, "allowed_hosts", normalized)

    def is_host_allowed(self, host: str) -> bool:
        return host.lower().strip() in self.allowed_hosts


class SecretStore(Protocol):
    def get_secret(self, credentials_ref: str) -> SecretEntry | None:
        ...


class DictSecretStore:
    def __init__(
        self,
        entries: Mapping[str, SecretEntry | tuple[str, Iterable[str]]],
    ) -> None:
        self._store: dict[str, SecretEntry] = {}
        for ref, item in entries.items():
            if isinstance(item, SecretEntry):
                self._store[ref] = item
            else:
                val, hosts = item
                self._store[ref] = SecretEntry(Secret(val), frozenset(hosts))

    def get_secret(self, credentials_ref: str) -> SecretEntry | None:
        return self._store.get(credentials_ref)

    def set_secret(self, credentials_ref: str, value: str, allowed_hosts: Iterable[str]) -> None:
        self._store[credentials_ref] = SecretEntry(Secret(value), frozenset(allowed_hosts))


class KeyringSecretStore:
    SERVICE_NAME: Final[str] = "agent_runtime"

    def __init__(
        self,
        default_hosts_map: Mapping[str, Iterable[str]] | None = None,
        service_name: str = SERVICE_NAME,
    ) -> None:
        self.service_name = service_name
        self.default_hosts_map = {
            k: frozenset(h.lower() for h in v)
            for k, v in (default_hosts_map or {}).items()
        }

    def get_secret(self, credentials_ref: str) -> SecretEntry | None:
        raw: str | None = None
        try:
            import keyring
            raw = keyring.get_password(self.service_name, credentials_ref)
        except Exception:
            # Headless Linux/WSL/SSH environments without D-Bus SecretService fall back to env vars
            raw = None

        if not raw:
            import os
            env_candidates = (
                credentials_ref.upper().replace("-", "_"),
                f"AGENT_RUNTIME_SECRET_{credentials_ref.upper().replace('-', '_')}",
            )
            for env_name in env_candidates:
                env_val = os.environ.get(env_name)
                if env_val and env_val.strip():
                    hosts = self.default_hosts_map.get(credentials_ref, frozenset())
                    return SecretEntry(Secret(env_val.strip()), hosts)
            return None

        if raw.strip().startswith("{"):
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    if "secret" not in data or not isinstance(data["secret"], str):
                        raise ValueError("Malformed JSON secret: 'secret' field is missing or not a string")
                    hosts = frozenset(h.lower() for h in data.get("allowed_hosts", []))
                    return SecretEntry(Secret(data["secret"]), hosts)
            except Exception as exc:
                raise ValueError(f"Keyring entry for '{credentials_ref}' contains malformed JSON: {exc}") from exc

        hosts = self.default_hosts_map.get(credentials_ref, frozenset())
        return SecretEntry(Secret(raw), hosts)


def _redact_log_arg(v: object) -> object:
    if isinstance(v, int | float | bool) or v is None:
        return v
    if isinstance(v, str):
        return str(redact_sensitive_text(v))
    s = str(v)
    redacted = str(redact_sensitive_text(s))
    return redacted if redacted != s else v


class RedactingLoggingFilter(logging.Filter):
    """Logging filter that scrubs sensitive patterns from messages, args and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = str(redact_sensitive_text(record.msg))
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: _redact_log_arg(v)
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    _redact_log_arg(v)
                    for v in record.args
                )
        if record.exc_text:
            record.exc_text = str(redact_sensitive_text(record.exc_text))
        return True

    
def install_log_redaction(root_logger: logging.Logger | None = None) -> None:
    target = root_logger or logging.getLogger()
    filt = RedactingLoggingFilter()
    for handler in target.handlers:
        if not any(isinstance(f, RedactingLoggingFilter) for f in handler.filters):
            handler.addFilter(filt)