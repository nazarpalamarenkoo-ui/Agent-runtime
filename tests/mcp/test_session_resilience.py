import asyncio
from pathlib import Path
import subprocess
import sys
import time
import pytest
import psutil

from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.mcp.contracts import McpRecipe, WorkingDirKind
from agent_runtime.mcp.job_object import WindowsJobObject
from agent_runtime.mcp.recipes import ResolvedRecipe
from agent_runtime.mcp.session import McpSession, McpSessionError


@pytest.mark.asyncio
async def test_nonexistent_command_fails_fast(tmp_path: Path):
    fake_exe = tmp_path / "nonexistent_executable_12345.exe"
    recipe = McpRecipe(
        slug=SpecId("bad_tool"),
        version="1.0.0",
        command="nonexistent_executable_12345.exe",
        working_dir=WorkingDirKind.none,
        operations={"ping": ToolEffect.read},
        startup_timeout_seconds=10.0,
    )
    resolved = ResolvedRecipe(recipe=recipe, resolved_executable=fake_exe)
    session = McpSession(resolved)

    t0 = time.perf_counter()
    with pytest.raises(McpSessionError):
        await session.start()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5, f"Startup failure took {elapsed:.2f}s; expected < 1.5s"


@pytest.mark.asyncio
async def test_event_loop_not_blocked_during_spawn(tmp_path: Path):
    max_tick_delay = 0.0

    async def loop_monitor():
        nonlocal max_tick_delay
        for _ in range(15):
            t_start = time.perf_counter()
            await asyncio.sleep(0.02)
            delay = time.perf_counter() - t_start - 0.02
            if delay > max_tick_delay:
                max_tick_delay = delay

    monitor_task = asyncio.create_task(loop_monitor())

    recipe = McpRecipe(
        slug=SpecId("fs"),
        version="1.0.0",
        command="python",
        working_dir=WorkingDirKind.none,
        operations={"read": ToolEffect.read},
        startup_timeout_seconds=3.0,
    )
    resolved = ResolvedRecipe(recipe=recipe, resolved_executable=Path(sys.executable))
    session = McpSession(resolved)

    try:
        await session.start()
    except Exception:
        pass
    finally:
        await session.close()

    await monitor_task
    assert max_tick_delay < 0.15