from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import logging

from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.llm.contracts import LLMError, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

FAILOVER_ERROR_CODES: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.llm_rate_limit,
        ErrorCode.llm_unavailable,
        ErrorCode.llm_timeout,
        ErrorCode.llm_forbidden,
    }
)


@dataclass(frozen=True, slots=True)
class FallbackCandidate:
    profile_id: str
    model: str
    adapter: LLMAdapter
    context_window: int | None = None
    reserved_response_tokens: int | None = None


FallbackCallback = Callable[[str, str, ErrorCode, str], Awaitable[None] | None]
RequestAdapterCallback = Callable[[LLMRequest, FallbackCandidate], LLMRequest]


def _fit_request_to_candidate(request: LLMRequest, cand: FallbackCandidate) -> LLMRequest:
    updates: dict[str, object] = {}
    if cand.model != request.model:
        updates["model"] = cand.model
    if cand.reserved_response_tokens is not None and (
        request.max_tokens is None or request.max_tokens > cand.reserved_response_tokens
    ):
        updates["max_tokens"] = cand.reserved_response_tokens

    if cand.context_window is not None and len(request.messages) > 3:
        # Preserve system + task + latest tail when failing over to a smaller context window
        max_bytes = max(2048, int(cand.context_window * 2.2))
        total_bytes = sum(len((m.content or "").encode("utf-8")) for m in request.messages)
        if total_bytes > max_bytes:
            head = list(request.messages[:2])
            tail: list = []
            budget_left = max(512, max_bytes - sum(len((m.content or "").encode("utf-8")) for m in head))
            for msg in reversed(request.messages[2:]):
                msg_b = len((msg.content or "").encode("utf-8")) + 64
                if msg_b <= budget_left or not tail:
                    tail.append(msg)
                    budget_left -= msg_b
                else:
                    break
            tail.reverse()
            # Avoid starting tail with an orphaned tool message
            while tail and tail[0].role == "tool":
                tail.pop(0)
            updates["messages"] = tuple(head + tail)

    return request.model_copy(update=updates) if updates else request


class FallbackLLMAdapter:
    """LLMAdapter that tries candidates in order on transient/quota LLMError."""

    def __init__(
        self,
        candidates: Sequence[FallbackCandidate],
        *,
        on_fallback: FallbackCallback | None = None,
        request_adapter: RequestAdapterCallback | None = None,
    ) -> None:
        if not candidates:
            raise ValueError("FallbackLLMAdapter requires at least one candidate")
        self._candidates: tuple[FallbackCandidate, ...] = tuple(candidates)
        self._on_fallback = on_fallback
        self._request_adapter = request_adapter
        self._active_index: int = 0

    @property
    def active_candidate(self) -> FallbackCandidate:
        return self._candidates[self._active_index]

    async def generate(self, request: LLMRequest) -> LLMResponse:
        last_error: LLMError | None = None
        total = len(self._candidates)

        for offset in range(total):
            idx = (self._active_index + offset) % total
            cand = self._candidates[idx]
            if self._request_adapter is not None:
                eff_req = self._request_adapter(request, cand)
            else:
                eff_req = _fit_request_to_candidate(request, cand)
            try:
                resp = await cand.adapter.generate(eff_req)
                self._active_index = idx
                return resp
            except LLMError as exc:
                last_error = exc
                if exc.code not in FAILOVER_ERROR_CODES or offset == total - 1:
                    raise
                next_idx = (self._active_index + offset + 1) % total
                next_cand = self._candidates[next_idx]
                logger.warning(
                    "LLM failover: %s (%s) failed with %s; switching to %s (%s)",
                    cand.profile_id,
                    cand.model,
                    exc.code.value,
                    next_cand.profile_id,
                    next_cand.model,
                )
                if self._on_fallback is not None:
                    res = self._on_fallback(
                        cand.profile_id,
                        next_cand.profile_id,
                        exc.code,
                        exc.message,
                    )
                    if res is not None:
                        await res

        assert last_error is not None
        raise last_error
