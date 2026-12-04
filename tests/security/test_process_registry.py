import subprocess
import sys
import time
from pathlib import Path
import psutil
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import RunId
from agent_runtime.mcp.process_registry import (
    cleanup_orphan_mcp_processes,
    register_mcp_process,
)
from agent_runtime.storage.database import open_storage


@pytest.mark.asyncio
async def test_process_registry_cleans_up_orphaned_processes(tmp_path: Path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    ps_proc = psutil.Process(proc.pid)
    pid = proc.pid
    birth_time = ps_proc.create_time()

    try:
        async with open_storage(tmp_path, SystemClock()) as storage:
            await register_mcp_process(storage, pid, birth_time, "orphan_server", RunId("run_crash"))

            killed_count = await cleanup_orphan_mcp_processes(storage)
            assert killed_count == 1

            time.sleep(0.1)
            assert not psutil.pid_exists(pid)
    finally:
        # Close Popen file descriptor to avoid ResourceWarning
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait(timeout=2.0)