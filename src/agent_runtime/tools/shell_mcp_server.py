from __future__ import annotations

import asyncio
import atexit
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import uuid

from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]

server = MCPServer(name="shell_sandbox_server", version="1.0.0")

MAX_EXEC_OUTPUT_CHARS = 24_000
MAX_PROC_BUFFER_CHARS = 65_536
MAX_CONCURRENT_PROCS = 12

_DANGEROUS_HOST_PATTERNS = (
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(?:\s|$)"),
    re.compile(r"\bmkfs\.[a-z0-9]+\b"),
    re.compile(r"\bformat\s+[a-zA-Z]:"),
    re.compile(r"\bshutdown\b"),
    re.compile(r"\breboot\b"),
    re.compile(r"\bdel\s+/[sqf]+\s+[a-zA-Z]:\\(?:\s|$)", re.IGNORECASE),
)


def _workspace_root() -> Path:
    return Path(os.getcwd()).resolve()


def _resolve_cwd(rel_cwd: str) -> Path:
    root = _workspace_root()
    raw = (rel_cwd or ".").strip() or "."
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ToolError(
            f"SECURITY_DENIED: Working directory '{rel_cwd}' escapes workspace root '{root}'."
        ) from exc
    if not target.exists() or not target.is_dir():
        raise ToolError(f"INVALID_CWD: Directory '{rel_cwd}' does not exist in workspace.")
    return target


def _check_command_safety(command: str, sandbox_mode: str) -> None:
    cmd = command.strip()
    if not cmd:
        raise ToolError("INVALID_ARGUMENT: 'command' must not be empty.")
    if sandbox_mode == "host_restricted":
        for pat in _DANGEROUS_HOST_PATTERNS:
            if pat.search(cmd):
                raise ToolError(
                    "SECURITY_DENIED: Command matches a destructive host-level pattern. "
                    "Use sandbox_mode='docker' for system-wide operations."
                )


def _build_argv(
    command: str,
    cwd: Path,
    sandbox_mode: str,
    docker_image: str,
) -> tuple[list[str], Path]:
    mode = (sandbox_mode or "host_restricted").strip().lower()
    if mode not in ("host_restricted", "docker", "wsl"):
        raise ToolError(
            f"INVALID_ARGUMENT: Unknown sandbox_mode '{sandbox_mode}'. "
            "Use 'host_restricted', 'docker', or 'wsl'."
        )

    if mode == "docker":
        img = (docker_image or "").strip()
        if not img:
            raise ToolError(
                "INVALID_ARGUMENT: sandbox_mode='docker' requires a non-empty 'docker_image'."
            )
        if not shutil.which("docker"):
            raise ToolError(
                "MISSING_DEPENDENCY: 'docker' CLI not found on PATH. "
                "Install Docker or use sandbox_mode='host_restricted'."
            )
        root = _workspace_root()
        rel_sub = cwd.relative_to(root).as_posix()
        container_wd = "/work" if rel_sub in ("", ".") else f"/work/{rel_sub}"
        argv = [
            "docker",
            "run",
            "--rm",
            "-i",
            "-v",
            f"{root}:/work",
            "-w",
            container_wd,
            img,
            "sh",
            "-lc",
            command,
        ]
        return argv, root

    if mode == "wsl":
        if not shutil.which("wsl"):
            raise ToolError(
                "MISSING_DEPENDENCY: 'wsl' CLI not found on PATH. "
                "Install WSL2 or use sandbox_mode='host_restricted'."
            )
        argv = ["wsl", "-e", "bash", "-lc", command]
        return argv, cwd

    # Native host_restricted mode (zero external dependencies)
    if sys.platform == "win32":
        shell_exe = os.environ.get("COMSPEC") or "cmd.exe"
        argv = [shell_exe, "/d", "/s", "/c", command]
    else:
        shell_exe = shutil.which("bash") or "/bin/sh"
        argv = [shell_exe, "-lc", command]
    return argv, cwd


def _kill_pid_tree(pid: int) -> None:
    if pid <= 0:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                os.kill(pid, signal.SIGKILL)
    except Exception:
        pass


def _truncate_tail(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return "... [truncated]\n" + text[-limit:], True


@dataclass
class _ManagedProcess:
    proc_id: str
    command: str
    cwd: str
    sandbox_mode: str
    process: asyncio.subprocess.Process
    started_at: float = field(default_factory=time.time)
    buffer: str = ""
    total_chars: int = 0
    reader_task: asyncio.Task[None] | None = None

    def append_output(self, chunk: str) -> None:
        if not chunk:
            return
        self.total_chars += len(chunk)
        self.buffer += chunk
        if len(self.buffer) > MAX_PROC_BUFFER_CHARS:
            self.buffer = self.buffer[-MAX_PROC_BUFFER_CHARS:]

    def read_since(self, since_offset: int, max_chars: int) -> tuple[str, int]:
        buf_start = self.total_chars - len(self.buffer)
        eff_offset = max(since_offset, buf_start)
        rel_idx = max(0, eff_offset - buf_start)
        chunk = self.buffer[rel_idx : rel_idx + max_chars]
        next_offset = eff_offset + len(chunk)
        return chunk, next_offset


_PROCESSES: dict[str, _ManagedProcess] = {}


def _cleanup_all_processes() -> None:
    for mp in list(_PROCESSES.values()):
        if mp.process.returncode is None and mp.process.pid:
            _kill_pid_tree(mp.process.pid)
    _PROCESSES.clear()


atexit.register(_cleanup_all_processes)


async def _drain_stream(mp: _ManagedProcess) -> None:
    assert mp.process.stdout is not None
    try:
        while True:
            raw = await mp.process.stdout.read(4096)
            if not raw:
                break
            mp.append_output(raw.decode("utf-8", errors="replace"))
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        mp.append_output(f"\n[reader_error: {exc}]\n")


async def _spawn_sandbox_process(
    *,
    command: str,
    cwd: Path,
    sandbox_mode: str,
    docker_image: str,
    with_stdin: bool,
) -> asyncio.subprocess.Process:
    stdin_pipe = asyncio.subprocess.PIPE if with_stdin else None
    mode = (sandbox_mode or "host_restricted").strip().lower()
    if mode == "host_restricted" and sys.platform == "win32":
        return await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdin=stdin_pipe,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    argv, exec_cwd = _build_argv(command, cwd, sandbox_mode, docker_image)
    creation_kwargs: dict[str, Any] = {}
    if sys.platform != "win32":
        creation_kwargs["start_new_session"] = True
    return await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(exec_cwd),
        stdin=stdin_pipe,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        **creation_kwargs,
    )


@server.tool(
    description=(
        "Execute any shell command inside the workspace (supports Python, Node, Rust/Cargo, "
        "C/C++, NASM, Make/CMake, Go, QEMU, GDB, etc.). Uses native host_restricted mode by "
        "default; docker and wsl are optional opt-in modes."
    )
)
async def shell_exec(
    command: str,
    cwd: str = ".",
    timeout_seconds: float = 120.0,
    sandbox_mode: str = "host_restricted",
    docker_image: str = "",
) -> str:
    _check_command_safety(command, sandbox_mode)
    resolved_cwd = _resolve_cwd(cwd)
    clamped_timeout = max(1.0, min(float(timeout_seconds), 600.0))

    t0 = time.monotonic()
    proc = await _spawn_sandbox_process(
        command=command,
        cwd=resolved_cwd,
        sandbox_mode=sandbox_mode,
        docker_image=docker_image,
        with_stdin=False,
    )

    timed_out = False
    try:
        raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=clamped_timeout)
    except TimeoutError:
        timed_out = True
        if proc.pid:
            _kill_pid_tree(proc.pid)
        try:
            raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
        except Exception:
            raw_out = b""

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    output_text = raw_out.decode("utf-8", errors="replace")
    output_text, truncated = _truncate_tail(output_text, MAX_EXEC_OUTPUT_CHARS)

    return json.dumps(
        {
            "ok": (not timed_out) and proc.returncode == 0,
            "exit_code": proc.returncode,
            "timed_out": timed_out,
            "elapsed_ms": elapsed_ms,
            "sandbox_mode": sandbox_mode,
            "truncated": truncated,
            "output": output_text,
        },
        ensure_ascii=False,
    )


@server.tool(
    description=(
        "Start a background process (e.g. dev server, database, QEMU serial console, GDB) "
        "and return its proc_id for incremental proc_read / proc_write / proc_stop."
    )
)
async def proc_start(
    command: str,
    cwd: str = ".",
    sandbox_mode: str = "host_restricted",
    docker_image: str = "",
) -> str:
    _check_command_safety(command, sandbox_mode)
    active_count = sum(1 for p in _PROCESSES.values() if p.process.returncode is None)
    if active_count >= MAX_CONCURRENT_PROCS:
        raise ToolError(
            f"RESOURCE_LIMIT: Maximum {MAX_CONCURRENT_PROCS} concurrent background processes reached. "
            "Stop unused processes with proc_stop first."
        )

    resolved_cwd = _resolve_cwd(cwd)
    proc = await _spawn_sandbox_process(
        command=command,
        cwd=resolved_cwd,
        sandbox_mode=sandbox_mode,
        docker_image=docker_image,
        with_stdin=True,
    )

    proc_id = f"proc_{uuid.uuid4().hex[:8]}"
    mp = _ManagedProcess(
        proc_id=proc_id,
        command=command,
        cwd=cwd,
        sandbox_mode=sandbox_mode,
        process=proc,
    )
    mp.reader_task = asyncio.create_task(_drain_stream(mp))
    _PROCESSES[proc_id] = mp

    # Give the process a tiny moment to flush initial banner / immediate crash error
    await asyncio.sleep(0.15)
    initial_out, next_offset = mp.read_since(0, 4096)

    return json.dumps(
        {
            "proc_id": proc_id,
            "pid": proc.pid,
            "running": proc.returncode is None,
            "exit_code": proc.returncode,
            "next_offset": next_offset,
            "initial_output": initial_out,
        },
        ensure_ascii=False,
    )


@server.tool(
    description="Read incremental stdout/stderr output from a background process started via proc_start."
)
async def proc_read(
    proc_id: str,
    since_offset: int = 0,
    max_chars: int = 16000,
) -> str:
    mp = _PROCESSES.get(proc_id)
    if mp is None:
        raise ToolError(f"NOT_FOUND: Unknown proc_id '{proc_id}'.")
    clamped = max(256, min(int(max_chars), MAX_PROC_BUFFER_CHARS))
    chunk, next_offset = mp.read_since(max(0, int(since_offset)), clamped)
    return json.dumps(
        {
            "proc_id": proc_id,
            "running": mp.process.returncode is None,
            "exit_code": mp.process.returncode,
            "next_offset": next_offset,
            "output": chunk,
        },
        ensure_ascii=False,
    )


@server.tool(
    description="Write text to stdin of a running background process (e.g. GDB or interactive shell)."
)
async def proc_write(proc_id: str, data: str) -> str:
    mp = _PROCESSES.get(proc_id)
    if mp is None:
        raise ToolError(f"NOT_FOUND: Unknown proc_id '{proc_id}'.")
    if mp.process.returncode is not None:
        raise ToolError(
            f"PROCESS_EXITED: Process '{proc_id}' already exited with code {mp.process.returncode}."
        )
    if mp.process.stdin is None:
        raise ToolError(f"NO_STDIN: Process '{proc_id}' does not accept stdin.")
    mp.process.stdin.write(data.encode("utf-8"))
    await mp.process.stdin.drain()
    return json.dumps({"ok": True, "proc_id": proc_id, "bytes_written": len(data.encode("utf-8"))})


@server.tool(
    description="Terminate a background process and its child process tree, returning its final output."
)
async def proc_stop(proc_id: str) -> str:
    mp = _PROCESSES.pop(proc_id, None)
    if mp is None:
        raise ToolError(f"NOT_FOUND: Unknown proc_id '{proc_id}'.")
    if mp.process.returncode is None and mp.process.pid:
        _kill_pid_tree(mp.process.pid)
        try:
            await asyncio.wait_for(mp.process.wait(), timeout=3.0)
        except Exception:
            pass
    if mp.reader_task is not None and not mp.reader_task.done():
        mp.reader_task.cancel()
        try:
            await mp.reader_task
        except Exception:
            pass
    tail, truncated = _truncate_tail(mp.buffer, 8192)
    return json.dumps(
        {
            "ok": True,
            "proc_id": proc_id,
            "exit_code": mp.process.returncode,
            "truncated": truncated,
            "final_output": tail,
        },
        ensure_ascii=False,
    )


@server.tool(description="List all managed background processes and their current status.")
async def proc_list() -> str:
    items = [
        {
            "proc_id": mp.proc_id,
            "pid": mp.process.pid,
            "command": mp.command,
            "cwd": mp.cwd,
            "sandbox_mode": mp.sandbox_mode,
            "running": mp.process.returncode is None,
            "exit_code": mp.process.returncode,
            "total_output_chars": mp.total_chars,
        }
        for mp in _PROCESSES.values()
    ]
    return json.dumps({"processes": items}, ensure_ascii=False)


if __name__ == "__main__":
    server.run()
