import time
from typing import Any

from agent_runtime.common.redaction import redact_sensitive_text

_LIVE_LLM_STREAMS: dict[tuple[str, str, int], dict[str, Any]] = {}


def publish_live_llm_progress(
    *,
    run_id: str,
    node_id: str,
    iteration: int,
    step: int,
    model: str,
    text_so_far: str,
    bytes_received: int,
    done: bool = False,
) -> None:
    if not run_id or not node_id:
        return
    key = (str(run_id), str(node_id), int(step))
    if done:
        _LIVE_LLM_STREAMS.pop(key, None)
        return

    safe_preview = str(redact_sensitive_text(text_so_far[-1200:])) if text_so_far else ""
    _LIVE_LLM_STREAMS[key] = {
        "run_id": str(run_id),
        "node_id": str(node_id),
        "iteration": int(iteration),
        "step": int(step),
        "model": model,
        "preview": safe_preview,
        "bytes_received": int(bytes_received),
        "updated_at": time.monotonic(),
    }


def get_active_streams_for_run(run_id: str | None) -> list[dict[str, Any]]:
    now = time.monotonic()
    stale_keys = [k for k, v in _LIVE_LLM_STREAMS.items() if now - float(v.get("updated_at", 0)) > 60.0]
    for k in stale_keys:
        _LIVE_LLM_STREAMS.pop(k, None)

    if run_id is None:
        return list(_LIVE_LLM_STREAMS.values())
    return [v for v in _LIVE_LLM_STREAMS.values() if v.get("run_id") == str(run_id)]