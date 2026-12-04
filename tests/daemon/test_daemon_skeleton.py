import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.daemon.discovery import (
    ControlInfo,
    is_daemon_process_alive,
    read_control_file,
    write_control_file_atomic,
)
from agent_runtime.daemon.lifecycle import DaemonServer
from agent_runtime.daemon.lock import DaemonAlreadyRunningError, DaemonLock
from agent_runtime.daemon.paths import control_json_path, daemon_lock_path, resolve_runtime_home
from agent_runtime.daemon.socket_bind import create_exclusive_loopback_socket


def test_resolve_runtime_home_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    custom_home = tmp_path / "custom_agent_home"
    monkeypatch.setenv("AGENT_RUNTIME_HOME", str(custom_home))

    resolved = resolve_runtime_home()
    assert resolved == custom_home.resolve()
    assert resolved.exists()


def test_exclusive_loopback_socket_prevents_port_hijacking():
    sock1, port = create_exclusive_loopback_socket("127.0.0.1", 0)
    try:
        assert port > 0
        # Second socket cannot bind same port due to SO_EXCLUSIVEADDRUSE
        sock2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(OSError):
                sock2.bind(("127.0.0.1", port))
        finally:
            sock2.close()
    finally:
        sock1.close()


def test_daemon_lock_excludes_second_instance_and_recovers_after_kill(tmp_path: Path):
    clock = SystemClock()
    info = ControlInfo(
        pid=os.getpid(),
        create_time=123456.0,
        host="127.0.0.1",
        port=54321,
        started_at=clock.now(),
    )
    write_control_file_atomic(tmp_path, info)

    lock1 = DaemonLock(tmp_path)
    lock1.acquire(timeout=0.5)
    try:
        # Second instance fails with info from control.json
        lock2 = DaemonLock(tmp_path)
        with pytest.raises(DaemonAlreadyRunningError) as exc_info:
            lock2.acquire(timeout=0.2, retry_interval=0.05)

        assert exc_info.value.control_info is not None
        assert exc_info.value.control_info.port == 54321
        assert "54321" in str(exc_info.value)
    finally:
        lock1.release()

    # Spawn subprocess holding lock and kill it via proc.kill() (like taskkill /F)
    holder_script = (
        f"import time; from pathlib import Path; "
        f"from agent_runtime.daemon.lock import DaemonLock; "
        f"l = DaemonLock(Path({repr(str(tmp_path))})); l.acquire(timeout=1.0); "
        f"Path({repr(str(tmp_path / 'locked.flag'))}).write_text('1'); "
        f"time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_script],
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    try:
        flag = tmp_path / "locked.flag"
        for _ in range(50):
            if flag.exists():
                break
            import time
            time.sleep(0.05)
        assert flag.exists()

        # Force-kill process holding lock
        proc.kill()
        proc.wait(timeout=3)

        # New instance should acquire lock within 5 seconds
        lock_after_kill = DaemonLock(tmp_path)
        lock_after_kill.acquire(timeout=5.0)
        assert lock_after_kill.is_locked
        lock_after_kill.release()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.asyncio
async def test_daemon_server_startup_and_clean_shutdown(tmp_path: Path):
    server = DaemonServer(runtime_home=tmp_path, is_daemon_process=False)

    serve_task = asyncio.create_task(server.serve())
    try:
        # Wait for control.json to appear
        for _ in range(60):
            if control_json_path(tmp_path).exists():
                break
            await asyncio.sleep(0.05)

        info = read_control_file(tmp_path)
        assert info is not None
        assert info.pid == os.getpid()
        assert info.port > 0
        assert is_daemon_process_alive(info)

        # Verify control.json contains no tokens
        raw_text = control_json_path(tmp_path).read_text(encoding="utf-8")
        assert "token" not in raw_text.lower()

        # Initiate graceful shutdown
        server.request_shutdown(drain_timeout=0.5)
        await asyncio.wait_for(serve_task, timeout=5.0)

        # After shutdown, control.json is removed and daemon.lock is released
        assert not control_json_path(tmp_path).exists()
        test_lock = DaemonLock(tmp_path)
        test_lock.acquire(timeout=0.5)
        test_lock.release()
    finally:
        if not serve_task.done():
            server.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task, return_exceptions=True)