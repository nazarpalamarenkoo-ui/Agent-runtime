import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import Field

from agent_runtime.common.redaction import redact_json_data, redact_sensitive_text
from agent_runtime.contracts.base import (
    JsonData,
    Sha256Hex,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
    UtcDatetime,
)
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.contracts import (
    ChatMessage,
    LLMRequest,
    ToolCallMessage,
    ToolDefinition,
)
from agent_runtime.validation.json_io import loads_strict

CURRENT_CASSETTE_VERSION: Final[int] = 1
DEFAULT_MAX_CASSETTE_BYTES: Final[int] = 10 * 1024 * 1024
VOLATILE_METADATA_KEYS: Final[frozenset[str]] = frozenset({"run_id", "call_id"})


class CassetteError(Exception):
    """Base exception for cassette loading and saving failures."""


class CassetteCorrupted(CassetteError):
    """Raised when cassette formatting, syntax, or hash verification fails."""


class CassetteVersionMismatch(CassetteError):
    """Raised when cassette has an unsupported schema version."""


class CassetteHeader(StrictModel):
    cassette_version: Literal[1] = 1
    created_at: UtcDatetime
    adapter_name: str


class NormalizedRequest(StrictModel):
    model: str
    messages: tuple[ChatMessage, ...]
    tools: tuple[ToolDefinition, ...] = Field(default=())
    temperature: StrictFiniteFloat | None = None
    max_tokens: StrictInt | None = None
    metadata: Mapping[str, JsonData] = Field(default_factory=dict)

    @property
    def prompt(self) -> str:
        for msg in reversed(self.messages):
            if msg.role == "user" and msg.content:
                return msg.content
        return ""

    @property
    def system_prompt(self) -> str | None:
        for msg in self.messages:
            if msg.role == "system":
                return msg.content
        return None


class ResponseOutcome(StrictModel):
    type: Literal["response"] = "response"
    content: str | None = None
    tool_calls: tuple[ToolCallMessage, ...] = Field(default=())
    model: str
    usage: Mapping[str, StrictInt] = Field(default_factory=dict)
    finish_reason: str | None = None


class ErrorOutcome(StrictModel):
    type: Literal["error"] = "error"
    code: ErrorCode
    message: str
    retry_after: StrictFiniteFloat | None = None


CassetteOutcome = Annotated[
    ResponseOutcome | ErrorOutcome,
    Field(discriminator="type"),
]


class CassetteEntry(StrictModel):
    node_key: str = ""
    request: NormalizedRequest
    request_hash: Sha256Hex
    outcome: CassetteOutcome


class CassetteData(StrictModel):
    header: CassetteHeader
    entries: tuple[CassetteEntry, ...] = ()


def normalize_request(req: LLMRequest) -> NormalizedRequest:
    clean_meta = {
        k: v for k, v in req.metadata.items()
        if k not in VOLATILE_METADATA_KEYS
    }

    norm_messages: list[ChatMessage] = []
    for msg in req.messages:
        redacted_content = str(redact_sensitive_text(msg.content)) if msg.content is not None else None
        redacted_tc: list[ToolCallMessage] = []
        for tc in msg.tool_calls:
            redacted_tc.append(
                ToolCallMessage(
                    id=tc.id,
                    type=tc.type,
                    function=tc.function.__class__(
                        name=tc.function.name,
                        arguments=redact_json_data(dict(tc.function.arguments)),
                    ),
                )
            )
        norm_messages.append(
            ChatMessage(
                role=msg.role,
                content=redacted_content,
                name=msg.name,
                tool_call_id=msg.tool_call_id,
                tool_calls=tuple(redacted_tc),
            )
        )

    norm_tools: list[ToolDefinition] = []
    for t in req.tools:
        norm_tools.append(
            ToolDefinition(
                name=t.name,
                description=str(redact_sensitive_text(t.description)),
                parameters=redact_json_data(dict(t.parameters)),
            )
        )

    return NormalizedRequest(
        model=req.model,
        messages=tuple(norm_messages),
        tools=tuple(norm_tools),
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        metadata=redact_json_data(clean_meta),
    )


def canonical_request_json(norm_req: NormalizedRequest) -> str:
    payload = norm_req.model_dump(mode="json")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_request_hash(norm_req: NormalizedRequest) -> str:
    return hashlib.sha256(canonical_request_json(norm_req).encode("utf-8")).hexdigest()


def load_cassette(path: Path | str, max_bytes: int = DEFAULT_MAX_CASSETTE_BYTES) -> CassetteData:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Cassette file '{file_path}' does not exist")

    size = file_path.stat().st_size
    if size > max_bytes:
        raise CassetteCorrupted(f"Cassette file size ({size} bytes) exceeds limit of {max_bytes} bytes")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        raise CassetteCorrupted(f"Cassette file '{file_path}' is not valid UTF-8: {err}") from err

    raw_lines = raw_text.split("\n")
    lines = [line.rstrip("\r") for line in raw_lines]
    if lines and lines[-1] == "":
        lines.pop()

    if not lines:
        raise CassetteCorrupted("Cassette file is empty (expected header at line 1)")

    header_raw = lines[0].strip()
    try:
        header_dict, header_dups = loads_strict(header_raw)
    except Exception as err:
        raise CassetteCorrupted(f"Line 1: Invalid JSON in header: {err}") from err

    if header_dups:
        raise CassetteCorrupted(f"Line 1: Duplicate JSON keys in header: {', '.join(header_dups)}")

    if not isinstance(header_dict, dict):
        raise CassetteCorrupted("Line 1: Cassette header must be a JSON object")

    ver = header_dict.get("cassette_version")
    if ver != CURRENT_CASSETTE_VERSION:
        raise CassetteVersionMismatch(f"Line 1: Unsupported cassette version '{ver}' (supported: {CURRENT_CASSETTE_VERSION})")

    try:
        header = CassetteHeader.model_validate(header_dict)
    except Exception as err:
        raise CassetteCorrupted(f"Line 1: Invalid header structure: {err}") from err

    entries: list[CassetteEntry] = []
    for line_idx, line in enumerate(lines[1:], start=2):
        stripped = line.strip()
        if not stripped:
            continue

        try:
            entry_dict, entry_dups = loads_strict(stripped)
        except Exception as err:
            raise CassetteCorrupted(f"Line {line_idx}: Invalid JSON entry: {err}") from err

        if entry_dups:
            raise CassetteCorrupted(f"Line {line_idx}: Duplicate keys in entry: {', '.join(entry_dups)}")

        if not isinstance(entry_dict, dict):
            raise CassetteCorrupted(f"Line {line_idx}: Entry must be a JSON object")

        try:
            entry = CassetteEntry.model_validate(entry_dict)
        except Exception as err:
            raise CassetteCorrupted(f"Line {line_idx}: Schema validation failed for entry: {err}") from err

        expected_hash = compute_request_hash(entry.request)
        if entry.request_hash != expected_hash:
            raise CassetteCorrupted(f"Line {line_idx}: Request hash mismatch. Recorded '{entry.request_hash}', computed '{expected_hash}'")

        entries.append(entry)

    return CassetteData(header=header, entries=tuple(entries))


def save_cassette(path: Path | str, cassette: CassetteData) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    temp_file = tempfile.NamedTemporaryFile(
        dir=target.parent,
        mode="w",
        encoding="utf-8",
        newline="\n",
        delete=False,
    )
    temp_path = Path(temp_file.name)

    try:
        with temp_file as f:
            header_json = json.dumps(cassette.header.model_dump(mode="json"), ensure_ascii=False)
            f.write(header_json + "\n")
            for entry in cassette.entries:
                entry_json = json.dumps(entry.model_dump(mode="json"), ensure_ascii=False)
                f.write(entry_json + "\n")

        os.replace(temp_path, target)
    except BaseException:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise