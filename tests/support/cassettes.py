from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.llm.recording import (
    RecordingLLMAdapter,
    ReplayLLMAdapter,
)


@asynccontextmanager
async def use_cassette(
    cassette_path: Path | str,
    inner_adapter: LLMAdapter | None = None,
    *,
    record: bool = False,
    overwrite: bool = True,
    assert_consumed: bool = True,
) -> AsyncIterator[LLMAdapter]:
    path = Path(cassette_path)

    if record:
        if inner_adapter is None:
            raise ValueError("inner_adapter is required when record=True")
        recorder = RecordingLLMAdapter(inner_adapter, path, overwrite=overwrite)
        try:
            yield recorder
        finally:
            if not recorder._cancelled:
                recorder.save()
    else:
        replay = ReplayLLMAdapter(path)
        try:
            yield replay
        finally:
            if assert_consumed:
                replay.assert_all_consumed()