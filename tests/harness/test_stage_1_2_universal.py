from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import RunId
from agent_runtime.context.contracts import ReactionKind, Turn, TurnReaction
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.harness.checkpoints import (
    clear_step_checkpoint,
    load_step_checkpoint,
    save_step_checkpoint,
)
from agent_runtime.llm.contracts import ChatMessage, LLMError, LLMRequest, LLMResponse
from agent_runtime.llm.router import FallbackCandidate, FallbackLLMAdapter
from agent_runtime.storage.database import open_storage
from agent_runtime.tools import shell_mcp_server as sh


@pytest.mark.asyncio
async def test_shell_exec_host_restricted_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    cmd = f'"{sys.executable}" -c "print(21 * 2)"'
    raw = await sh.shell_exec(command=cmd, cwd=".", timeout_seconds=15.0)
    data = json.loads(raw)
    assert data["ok"] is True
    assert data["exit_code"] == 0
    assert "42" in data["output"]

    # Workspace escape blocked
    with pytest.raises(Exception, match="SECURITY_DENIED"):
        await sh.shell_exec(command="echo hi", cwd="..")

    # Docker without image rejected cleanly (strictly opt-in)
    with pytest.raises(Exception, match="docker_image"):
        await sh.shell_exec(command="echo hi", sandbox_mode="docker", docker_image="")


@pytest.mark.asyncio
async def test_shell_background_process_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    script = (
        "import sys; "
        "print('READY', flush=True); "
        "line = sys.stdin.readline().strip(); "
        "print(f'ECHO:{line}', flush=True)"
    )
    cmd = f'"{sys.executable}" -u -c "{script}"'

    started = json.loads(await sh.proc_start(command=cmd))
    proc_id = started["proc_id"]
    assert proc_id.startswith("proc_")

    # Wait briefly for READY
    out = started["initial_output"]
    offset = started["next_offset"]
    for _ in range(15):
        if "READY" in out:
            break
        await asyncio.sleep(0.1)
        rd = json.loads(await sh.proc_read(proc_id=proc_id, since_offset=offset))
        out += rd["output"]
        offset = rd["next_offset"]
    assert "READY" in out

    # Send interactive stdin
    await sh.proc_write(proc_id=proc_id, data="kernel_ok\n")
    for _ in range(15):
        if "ECHO:kernel_ok" in out:
            break
        await asyncio.sleep(0.1)
        rd = json.loads(await sh.proc_read(proc_id=proc_id, since_offset=offset))
        out += rd["output"]
        offset = rd["next_offset"]
    assert "ECHO:kernel_ok" in out

    listed = json.loads(await sh.proc_list())
    assert any(p["proc_id"] == proc_id for p in listed["processes"])

    stopped = json.loads(await sh.proc_stop(proc_id=proc_id))
    assert stopped["ok"] is True


class _FakeAdapter:
    def __init__(self, *, fail_code: ErrorCode | None = None, reply: str = "ok") -> None:
        self.fail_code = fail_code
        self.reply = reply
        self.seen_models: list[str] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.seen_models.append(request.model)
        if self.fail_code is not None:
            raise LLMError(self.fail_code, f"Simulated {self.fail_code.value}")
        return LLMResponse(content=self.reply, model=request.model)


@pytest.mark.asyncio
async def test_fallback_llm_adapter_switches_on_429() -> None:
    primary = _FakeAdapter(fail_code=ErrorCode.llm_rate_limit)
    secondary = _FakeAdapter(reply='{"status":"ok"}')
    switched: list[tuple[str, str, ErrorCode]] = []

    router = FallbackLLMAdapter(
        [
            FallbackCandidate("gemini_primary", "gemini-3.8-flash", primary),
            FallbackCandidate("groq_backup", "qwen/qwen3.8-27b", secondary),
        ],
        on_fallback=lambda src, dst, code, _msg: switched.append((src, dst, code)),
    )

    req = LLMRequest.from_prompt("hello", model="gemini-3.8-flash")
    resp = await router.generate(req)
    assert resp.content == '{"status":"ok"}'
    assert resp.model == "qwen/qwen3.8-27b"
    assert primary.seen_models == ["gemini-3.8-flash"]
    assert secondary.seen_models == ["qwen/qwen3.8-27b"]
    assert switched == [("gemini_primary", "groq_backup", ErrorCode.llm_rate_limit)]
    assert router.active_candidate.profile_id == "groq_backup"


@pytest.mark.asyncio
async def test_step_level_checkpoint_save_load_clear(tmp_path: Path) -> None:
    db_dir = tmp_path / "cp_db"
    async with open_storage(db_dir, SystemClock()) as storage:
        key = NodeKey(run_id=RunId("run_test_cp_1"), node_id="developer", iteration=1)
        turn = Turn(
            step=3,
            assistant_message=ChatMessage(role="assistant", content="Working on step 3"),
            reactions=(
                TurnReaction(
                    kind=ReactionKind.tool_result,
                    tool_name="shell",
                    content="build ok",
                    is_error=False,
                ),
            ),
        )

        await save_step_checkpoint(
            storage=storage,
            key=key,
            step_index=3,
            turns=[turn],
            action_ledger=["step 3: shell.shell_exec -> succeeded"],
            seen_call_signatures={"sig_1": 1},
            counters={"total_tool_calls_count": 4, "total_tokens_consumed": 1200},
        )

        loaded = await load_step_checkpoint(storage, key)
        assert loaded is not None
        assert loaded["step_index"] == 3
        assert len(loaded["turns"]) == 1
        assert loaded["counters"]["total_tool_calls_count"] == 4
        assert loaded["action_ledger"] == ["step 3: shell.shell_exec -> succeeded"]

        await clear_step_checkpoint(storage, key)
        assert await load_step_checkpoint(storage, key) is None
