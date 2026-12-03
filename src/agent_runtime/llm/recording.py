import asyncio
from collections import deque
from pathlib import Path
from types import TracebackType
from typing import Self, Any

from agent_runtime.common.clock import Clock, SystemClock
from agent_runtime.llm.cassette import (
    CassetteData,
    CassetteEntry,
    CassetteHeader,
    ErrorOutcome,
    NormalizedRequest,
    ResponseOutcome,
    compute_request_hash,
    load_cassette,
    normalize_request,
    save_cassette,
)
from agent_runtime.llm.contracts import LLMError, LLMRequest, LLMResponse


class ReplayError(Exception):
    """Base exception for LLM replay failures."""


class ReplayMismatch(ReplayError):
    """Raised when recorded request hash does not match incoming request."""


class ReplayExhausted(ReplayError):
    """Raised when a node requests more LLM responses than recorded in cassette."""


class ReplayUnconsumed(ReplayError):
    """Raised when cassette has leftover unconsumed responses at test completion."""


class RecordingAborted(ReplayError):
    """Raised when cassette recording is aborted due to an error, cancellation or premature exit."""


def format_request_diff(expected: NormalizedRequest, actual: NormalizedRequest) -> str:
    diff_lines = []

    if expected.model != actual.model:
        diff_lines.append(f"model: expected '{expected.model}', got '{actual.model}'")

    if expected.temperature != actual.temperature:
        diff_lines.append(f"temperature: expected '{expected.temperature}', got '{actual.temperature}'")

    if len(expected.messages) != len(actual.messages):
        diff_lines.append(f"messages count: expected {len(expected.messages)}, got {len(actual.messages)}")

    for idx, (exp_m, act_m) in enumerate(zip(expected.messages, actual.messages, strict=False)):
        if exp_m.role != act_m.role:
            diff_lines.append(f"message[{idx}].role: expected '{exp_m.role}', got '{act_m.role}'")
        exp_c, act_c = exp_m.content or "", act_m.content or ""
        if exp_c != act_c:
            len_e, len_a = len(exp_c), len(act_c)
            min_l = min(len_e, len_a)
            diff_offset = next((i for i in range(min_l) if exp_c[i] != act_c[i]), min_l)
            ctx_start = max(0, diff_offset - 15)
            ctx_end = min(min_l, diff_offset + 25)
            diff_lines.append(
                f"message[{idx}].content (role={exp_m.role}): len {len_e} vs {len_a}; "
                f"diff at {diff_offset}: ...{repr(exp_c[ctx_start:ctx_end])}... vs ...{repr(act_c[ctx_start:ctx_end])}..."
            )

    if len(expected.tools) != len(actual.tools):
        diff_lines.append(f"tools count: expected {len(expected.tools)}, got {len(actual.tools)}")

    if expected.metadata != actual.metadata:
        diff_lines.append(f"metadata: expected {expected.metadata}, got {actual.metadata}")

    if not diff_lines:
        diff_lines.append("Payload formatting or messages sequence mismatch")

    return "\n".join(diff_lines)


class ReplayLLMAdapter:

    def __init__(self, cassette_path: Path | str) -> None:
        self.cassette_path = Path(cassette_path)
        self.data: CassetteData = load_cassette(self.cassette_path)
        self.first_error: ReplayError | None = None

        self._queues: dict[str, deque[CassetteEntry]] = {}
        for entry in self.data.entries:
            self._queues.setdefault(entry.node_key, deque()).append(entry)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        node_key = str(request.metadata.get("node_id", ""))
        norm_req = normalize_request(request)
        actual_hash = compute_request_hash(norm_req)

        queue = self._queues.get(node_key)
        if not queue:
            err = ReplayExhausted(
                f"Replay exhausted for node '{node_key}'. No recorded responses remaining in cassette."
            )
            if self.first_error is None:
                self.first_error = err
            raise err

        entry = queue.popleft()

        if entry.request_hash != actual_hash:
            diff_msg = format_request_diff(entry.request, norm_req)
            mismatch_err = ReplayMismatch(
                f"Replay request mismatch for node '{node_key}' (hash {actual_hash[:8]} != expected {entry.request_hash[:8]}):\n"
                f"{diff_msg}"
            )
            if self.first_error is None:
                self.first_error = mismatch_err
            raise mismatch_err

        outcome = entry.outcome
        if isinstance(outcome, ResponseOutcome):
            return LLMResponse(
                content=outcome.content,
                tool_calls=outcome.tool_calls,      
                model=outcome.model,
                usage=dict(outcome.usage),
                finish_reason=outcome.finish_reason,
            )
        else:
            raise LLMError(
                code=outcome.code,
                message=outcome.message,
                retry_after=outcome.retry_after,
            )

    def assert_all_consumed(self) -> None:
        if self.first_error is not None:
            raise self.first_error

        unconsumed: dict[str, int] = {
            k: len(q) for k, q in self._queues.items() if len(q) > 0
        }
        if unconsumed:
            summary = ", ".join(f"node '{k}': {cnt}" for k, cnt in sorted(unconsumed.items()))
            raise ReplayUnconsumed(f"Cassette has unconsumed recorded calls: {summary}")


class RecordingLLMAdapter:

    def __init__(
        self,
        inner: Any,
        path: Path | str,
        *,
        adapter_name: str = "recording_adapter",
        overwrite: bool = False,
        clock: Clock | None = None,
    ) -> None:
        self.inner = inner
        self.path = Path(path)
        self.adapter_name = adapter_name
        self.overwrite = overwrite
        self.clock = clock or SystemClock()

        if self.path.exists() and not self.overwrite:
            raise FileExistsError(
                f"Cassette '{self.path}' already exists and overwrite=False. "
                "Specify overwrite=True to replace existing cassette."
            )

        self._entries: list[CassetteEntry] = []
        self._lock = asyncio.Lock()
        self._cancelled = False
        self._saved = False

    async def generate(self, request: LLMRequest) -> LLMResponse:
        norm_req = normalize_request(request)
        req_hash = compute_request_hash(norm_req)
        node_key = str(request.metadata.get("node_id", ""))

        try:
            response = await self.inner.generate(request)
            outcome = ResponseOutcome(
                content=response.content,
                tool_calls=response.tool_calls,
                model=response.model,
                usage=dict(response.usage),
                finish_reason=response.finish_reason,
            )
            async with self._lock:
                if not self._cancelled:
                    self._entries.append(
                        CassetteEntry(
                            node_key=node_key,
                            request=norm_req,
                            request_hash=req_hash,
                            outcome=outcome,
                        )
                    )
            return response

        except LLMError as err:
            outcome = ErrorOutcome(
                code=err.code,
                message=err.message,
                retry_after=err.retry_after,
            )
            async with self._lock:
                if not self._cancelled:
                    self._entries.append(
                        CassetteEntry(
                            node_key=node_key,
                            request=norm_req,
                            request_hash=req_hash,
                            outcome=outcome,
                        )
                    )
            raise

        except BaseException:
            async with self._lock:
                self._cancelled = True
            raise

    def save(self) -> None:
        """Saves recorded entries to cassette file atomically."""
        if self._cancelled:
            raise RecordingAborted("Recording was cancelled or encountered an error; cassette was not saved.")

        header = CassetteHeader(
            cassette_version=1,
            created_at=self.clock.now(),
            adapter_name=self.adapter_name,
        )
        cassette = CassetteData(header=header, entries=tuple(self._entries))
        save_cassette(self.path, cassette)
        self._saved = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._cancelled:
            if exc_type is None:
                raise RecordingAborted("Recording was cancelled or encountered an error; cassette was not saved.")
            return

        if exc_type is None:
            self.save()