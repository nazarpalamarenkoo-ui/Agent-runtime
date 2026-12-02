import json
from pathlib import Path
from typing import Any


class FileReadError(Exception):
    """Base class for failures of read_text_limited."""


class FileMissing(FileReadError):
    def __init__(self) -> None:
        super().__init__("file not found")


class FileTooLarge(FileReadError):
    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"file exceeds the {max_bytes}-byte limit")
        self.max_bytes = max_bytes


class FileUnreadable(FileReadError):
    """The file exists but the OS refused to read it (permissions, directory, I/O error)."""


class InvalidEncoding(FileReadError):
    def __init__(self) -> None:
        super().__init__("file is not valid UTF-8")


def decode_utf8(raw: bytes) -> str:
    return raw.decode("utf-8-sig")


def read_text_limited(path: Path, max_bytes: int) -> str:
    try:
        if path.stat().st_size > max_bytes:
            raise FileTooLarge(max_bytes)
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
    except FileNotFoundError as err:
        raise FileMissing from err
    except OSError as err:
        raise FileUnreadable(err.strerror or str(err)) from err
    if len(raw) > max_bytes:
        raise FileTooLarge(max_bytes)
    try:
        return decode_utf8(raw)
    except UnicodeDecodeError as err:
        raise InvalidEncoding from err


def _reject_constant(name: str) -> Any:
    raise ValueError(f"JSON constant {name} is not allowed")


def loads_strict(text: str) -> tuple[Any, tuple[str, ...]]:
    duplicates: list[str] = []

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result and key not in duplicates:
                duplicates.append(key)
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=hook, parse_constant=_reject_constant)
    return value, tuple(duplicates)
