import re
from collections.abc import Mapping
from typing import Any, Final, NewType

RedactedText = NewType("RedactedText", str)

SENSITIVE_WORDS: Final[frozenset[str]] = frozenset({
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "credentials",
})

ALLOWED_TOKEN_METRICS: Final[frozenset[str]] = frozenset({
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "max_tokens",
})

_REDACTION_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (
        re.compile(r"(?i)\b(Bearer\s+)[a-zA-Z0-9_\-\.~+/]+=*", re.ASCII),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)\b(Basic\s+)[A-Za-z0-9+/=]{8,}", re.ASCII),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"\bsk-(?:ant-)?[a-zA-Z0-9_-]{20,}\b", re.ASCII),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(r"\bgsk_[a-zA-Z0-9_-]{20,}\b", re.ASCII),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(r"\bart_[a-zA-Z0-9_-]{20,}\b", re.ASCII),
        "[REDACTED_TOKEN]",
    ),
    (
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,}\b", re.ASCII),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{82}\b", re.ASCII),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b", re.ASCII),
        "[REDACTED_AWS_KEY]",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b", re.ASCII),
        "[REDACTED_JWT]",
    ),
    (
        re.compile(
            r"""(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)\s*([:=]\s*)(['"]?)([^'"\s,;]{6,})\3""",
            re.ASCII,
        ),
        r"\1\2\3[REDACTED]\3",
    ),
)

SENSITIVE_KEY_MARKERS: Final[tuple[str, ...]] = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
)

def _split_words(key: str) -> list[str]:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", key)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return [w.lower() for w in re.split(r"[_\-\s]+", s2) if w]


def _is_sensitive_key(key: str) -> bool:
    clean_key = key.lower().strip()
    if clean_key in ALLOWED_TOKEN_METRICS or clean_key.endswith("_tokens"):
        return False
    if "api_key" in clean_key or "apikey" in clean_key:
        return True
    words = _split_words(key)
    return any(w in SENSITIVE_WORDS for w in words)


def redact_sensitive_text(text: str) -> RedactedText:
    if not text:
        return RedactedText(text)

    redacted = text
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    return RedactedText(redacted)


def redact_json_data(data: Any) -> Any:
    if isinstance(data, str):
        return str(redact_sensitive_text(data))
    if isinstance(data, Mapping):
        result = {}
        for k, v in data.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                redacted_str = str(redact_sensitive_text(str(v)))
                result[key_str] = redacted_str if "[REDACTED" in redacted_str else "[REDACTED]"
            else:
                result[key_str] = redact_json_data(v)
        return result
    if isinstance(data, list):
        return [redact_json_data(item) for item in data]
    if isinstance(data, tuple):
        return [redact_json_data(item) for item in data]
    return data

