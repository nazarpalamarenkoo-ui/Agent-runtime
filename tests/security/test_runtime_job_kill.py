import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
import psutil


def test_runtime_kill_destroys_mcp_subprocesses(tmp_path: Path):
    if sys.platform != "win32":
        pytest.skip("Windows Job Object process tree test")

    pid_file = tmp_path / "mcp_child.pid"

    # Simulate runtime: initialize Job Object and spawn long-lived child process
    runtime_script = f"""
import os, sys, time, subprocess
from pathlib import Path
from agent_runtime.mcp.job_object import init_runtime_job_object

init_runtime_job_object()

# Породжуємо MCP сервер (або фоновий процес)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({repr(str(pid_file))}).write_text(str(child.pid), encoding="utf-8")

# Рантайм залишається активним
time.sleep(60)
"""

    runtime_proc = subprocess.Popen(
        [sys.executable, "-c", runtime_script],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    try:
        # Wait for child process PID
        t0 = time.time()
        while not pid_file.exists() and time.time() - t0 < 5.0:
            time.sleep(0.1)

        assert pid_file.exists(), "Runtime script did not write child PID"
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())

        # Verify child process is alive in OS
        assert psutil.pid_exists(child_pid)
        child_p = psutil.Process(child_pid)
        assert child_p.is_running()

        # Hard-kill runtime process
        runtime_proc.kill()
        runtime_proc.wait(timeout=3)

        # Verify Windows kernel terminated child process via Job Object
        time.sleep(1.0)
        assert not psutil.pid_exists(child_pid) or not psutil.Process(child_pid).is_running(), (
            f"Orphan process leak: Child PID {child_pid} survived parent runtime crash!"
        )

    finally:
        if runtime_proc.poll() is None:
            runtime_proc.kill()
            try:
                runtime_proc.wait(timeout=2)
            except Exception:
                pass