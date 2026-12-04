import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import httpx
import psutil
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
import uvicorn

from agent_runtime.cli.client import ControlApiError, ControlClient
from agent_runtime.cli.main import main as agentctl_main
from agent_runtime.daemon.discovery import is_daemon_process_alive
from agent_runtime.daemon.lifecycle import spawn_daemon_background
from agent_runtime.daemon.lock import DaemonLock
from agent_runtime.daemon.paths import control_json_path, logs_dir_path, mcp_recipes_path
from agent_runtime.daemon.socket_bind import create_exclusive_loopback_socket

TEST_API_SECRET = "sk-loopback-provider-secret-key-9988776655"


class FakeLoopbackProvider:

    def __init__(self) -> None:
        self.hold_requests: bool = False
        self.tool_to_call: tuple[str, dict[str, Any]] | None = None
        self.in_flight_count: int = 0
        self.max_observed_in_flight: int = 0
        self._release_event = asyncio.Event()
        self._release_event.set()
        self._sock, self.port = create_exclusive_loopback_socket("127.0.0.1", 0)
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    def set_hold(self, hold: bool) -> None:
        self.hold_requests = hold
        if hold:
            self._release_event.clear()
        else:
            self._release_event.set()

    async def handle_completions(self, request: Request) -> JSONResponse:
        body = await request.json()
        messages = body.get("messages", [])
        model = body.get("model", "fake-gpt")

        self.in_flight_count += 1
        if self.in_flight_count > self.max_observed_in_flight:
            self.max_observed_in_flight = self.in_flight_count

        try:
            has_tool_msg = any(m.get("role") == "tool" for m in messages)
            if self.tool_to_call is not None and not has_tool_msg:
                t_name, t_args = self.tool_to_call
                return JSONResponse({
                    "id": "chatcmpl_tool",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_mcp_1",
                                "type": "function",
                                "function": {
                                    "name": t_name,
                                    "arguments": json.dumps(t_args),
                                },
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
                })

            if self.hold_requests:
                await self._release_event.wait()

            tool_content = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "tool"), "ok")
            return JSONResponse({
                "id": "chatcmpl_final",
                "model": model,
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"ans": f"done:{tool_content}"}),
                    },
                }],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            })
        finally:
            self.in_flight_count -= 1

    async def start(self) -> None:
        app = Starlette(routes=[Route("/v1/chat/completions", self.handle_completions, methods=["POST"])])
        cfg = uvicorn.Config(app=app, host="127.0.0.1", port=self.port, log_config=None, access_log=False)

        class _NoSigServer(uvicorn.Server):
            def install_signal_handlers(self) -> None:
                pass

        self._server = _NoSigServer(cfg)
        self._task = asyncio.create_task(self._server.serve(sockets=[self._sock]))
        await asyncio.sleep(0.1)

    async def stop(self) -> None:
        self.set_hold(False)
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
        try:
            self._sock.close()
        except OSError:
            pass


def _build_spec(
    provider_port: int,
    allowed_tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "pipeline": {"id": "acc_pipe", "name": "Acceptance Pipe", "version": 1},
        "default_llm_profile": "loopback",
        "llm_profiles": {
            "loopback": {
                "provider": "openai",
                "model": "fake-gpt",
                "credentials_ref": "loopback_key",
                "base_url": f"http://127.0.0.1:{provider_port}/v1",
            }
        },
        "agents": [{
            "id": "ag1",
            "profile": "assistant",
            "allowed_tools": allowed_tools or [],
        }],
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "work",
                "type": "agent",
                "agent_id": "ag1",
                "output_schema": {"$ref": "schemas/out.json"},
                "config": {"tool_timeout_seconds": 30.0, "approval_mode": "strict"},
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "work"},
            {"from": "work", "to": "out"},
        ],
    }


SCHEMAS = {
    "schemas/out.json": {
        "type": "object",
        "properties": {"ans": {"type": "string"}},
        "required": ["ans"],
        "additionalProperties": False,
    }
}


def _configure_mcp_recipes(runtime_home: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    file_server_script = repo_root / "scripts" / "file_mcp_server.py"
    fixture_server_script = repo_root / "tests" / "fixtures" / "test_mcp_server.py"
    recipes_data = {
        "schema_version": 1,
        "recipes": {
            "fs": {
                "slug": "fs",
                "version": "1.0.0",
                "command": sys.executable,
                "args": [str(file_server_script)],
                "env": {},
                "working_dir": "workspace",
                "operations": {"read": "read"},
                "startup_timeout_seconds": 10.0,
                "tool_timeout_seconds": 10.0,
                "shutdown_timeout_seconds": 3.0,
                "max_result_bytes": 65536,
                "max_concurrent_calls": 2,
            },
            "test-fixture": {
                "slug": "test-fixture",
                "version": "1.0.0",
                "command": sys.executable,
                "args": [str(fixture_server_script)],
                "env": {},
                "working_dir": "none",
                "operations": {
                    "append_log": "write",
                    "slow": "write",
                },
                "startup_timeout_seconds": 10.0,
                "tool_timeout_seconds": 30.0,
                "shutdown_timeout_seconds": 3.0,
                "max_result_bytes": 65536,
                "max_concurrent_calls": 2,
            },
        },
    }
    mcp_recipes_path(runtime_home).write_text(json.dumps(recipes_data, indent=2), encoding="utf-8")


def _taskkill_pid(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/F", "/PID", str(pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and psutil.pid_exists(pid):
        time.sleep(0.05)


@pytest.mark.asyncio
async def test_phase4_acceptance_crash_recovery_mcp_tree_isolation_and_sse_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    home = tmp_path / "runtime_home"
    home.mkdir(parents=True, exist_ok=True)
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws3 = tmp_path / "ws3"
    ws4 = tmp_path / "ws4"
    for idx, w in enumerate((ws1, ws2, ws3, ws4), start=1):
        w.mkdir(parents=True, exist_ok=True)
        (w / "info.txt").write_text(f"workspace_{idx}_data", encoding="utf-8")

    _configure_mcp_recipes(home)

    monkeypatch.setenv("AGENT_RUNTIME_HOME", str(home))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "tests.support.file_keyring.FileKeyringBackend")
    monkeypatch.setenv("TEST_KEYRING_FILE", str(tmp_path / "keyring_store.json"))

    # Store secret via agentctl secrets set
    monkeypatch.setattr("getpass.getpass", lambda _: TEST_API_SECRET)
    rc_sec = agentctl_main([
        "--runtime-home", str(home),
        "secrets", "set", "loopback_key", "--hosts", "127.0.0.1,localhost",
    ])
    assert rc_sec == 0

    provider = FakeLoopbackProvider()
    await provider.start()

    try:
        info1 = await asyncio.to_thread(spawn_daemon_background, home)
        client = ControlClient(runtime_home=home)

        try:
            provider.tool_to_call = ("fs__read", {"path": "info.txt"})
            provider.set_hold(True)

            spec = _build_spec(provider.port, allowed_tools=[{"tool": "fs", "operations": ["read"]}])
            r1 = await asyncio.to_thread(client.start_run, spec, {"i": 1}, workspace=str(ws1), schemas=SCHEMAS)
            r2 = await asyncio.to_thread(client.start_run, spec, {"i": 2}, workspace=str(ws2), schemas=SCHEMAS)
            r3 = await asyncio.to_thread(client.start_run, spec, {"i": 3}, workspace=str(ws3), schemas=SCHEMAS)

            # 4th concurrent run above max_active_runs (3) gets 429
            with pytest.raises(ControlApiError) as exc_max:
                await asyncio.to_thread(client.start_run, spec, {"i": 4}, workspace=str(ws4), schemas=SCHEMAS)
            assert exc_max.value.status_code == 429

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and provider.in_flight_count < 2:
                await asyncio.sleep(0.05)

            await asyncio.to_thread(client.cancel_run, r1["run_id"])
            await asyncio.to_thread(client.cancel_run, r3["run_id"])
            provider.set_hold(False)

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                d2 = await asyncio.to_thread(client.get_run, r2["run_id"])
                if d2["run"]["status"] == "succeeded":
                    break
                await asyncio.sleep(0.05)

            d1_final = await asyncio.to_thread(client.get_run, r1["run_id"])
            d2_final = await asyncio.to_thread(client.get_run, r2["run_id"])
            assert d1_final["run"]["status"] == "cancelled"
            assert d2_final["run"]["status"] == "succeeded"
            assert d2_final["output"] == {"ans": "done:workspace_2_data"}

            # Verify global event stream receives events from both runs
            global_evs = await asyncio.to_thread(client.get_events, None, after=0, limit=500)
            global_run_ids = {e["run_id"] for e in global_evs}
            assert r1["run_id"] in global_run_ids
            assert r2["run_id"] in global_run_ids

            # Start two new runs to test mid-flight taskkill /F
            provider.set_hold(True)
            rc_a = await asyncio.to_thread(client.start_run, spec, {"k": "a"}, workspace=str(ws1), schemas=SCHEMAS)
            rc_b = await asyncio.to_thread(client.start_run, spec, {"k": "b"}, workspace=str(ws2), schemas=SCHEMAS)
            run_a_id = rc_a["run_id"]
            run_b_id = rc_b["run_id"]

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and provider.in_flight_count < 2:
                await asyncio.sleep(0.05)
            assert provider.in_flight_count >= 2

            # Collect full daemon descendant tree (including venv launchers and child python.exe)
            daemon_proc = psutil.Process(info1.pid)
            descendant_procs = daemon_proc.children(recursive=True)
            descendant_pids = [p.pid for p in descendant_procs]
            assert len(descendant_pids) >= 2, "Expected active MCP child processes in daemon process tree"

            # Hard crash daemon via taskkill /F
            await asyncio.to_thread(_taskkill_pid, info1.pid)
            assert not is_daemon_process_alive(info1)

            # Wait up to 5s for Windows kernel to kill process tree via Job Object
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if not any(psutil.pid_exists(pid) for pid in descendant_pids):
                    break
                await asyncio.sleep(0.1)

            for child_pid in descendant_pids:
                assert not psutil.pid_exists(child_pid), (
                    f"Orphan process {child_pid} from daemon tree survived taskkill /F!"
                )

        finally:
            if is_daemon_process_alive(info1):
                await asyncio.to_thread(_taskkill_pid, info1.pid)

        # Start new daemon — both runs recover with attempt = 2
        provider.set_hold(False)
        info2 = await asyncio.to_thread(spawn_daemon_background, home)
        try:
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                da = await asyncio.to_thread(client.get_run, run_a_id)
                db = await asyncio.to_thread(client.get_run, run_b_id)
                if da["run"]["status"] == "succeeded" and db["run"]["status"] == "succeeded":
                    break
                await asyncio.sleep(0.1)

            da = await asyncio.to_thread(client.get_run, run_a_id)
            db = await asyncio.to_thread(client.get_run, run_b_id)
            assert da["run"]["status"] == "succeeded"
            assert db["run"]["status"] == "succeeded"

            work_node_a = next(n for n in da["nodes"] if n["key"]["node_id"] == "work")
            work_node_b = next(n for n in db["nodes"] if n["key"]["node_id"] == "work")
            assert work_node_a["attempt"] == 2
            assert work_node_b["attempt"] == 2

            # Test open SSE during shutdown: open global SSE and trigger shutdown
            base_url = f"http://{info2.host}:{info2.port}"
            default_token = (home / "tokens" / "default.token").read_text(encoding="utf-8").strip()
            headers = {"Authorization": f"Bearer {default_token}"}

            async with httpx.AsyncClient(base_url=base_url, trust_env=False) as hc:
                async with hc.stream("GET", "/v1/events/stream", headers=headers) as sse_stream:
                    assert sse_stream.status_code == 200
                    # Trigger daemon shutdown while SSE is open
                    shut_resp = await hc.post("/v1/shutdown", json={"drain_timeout": 0.5}, headers=headers)
                    assert shut_resp.status_code == 200
                    # Stream must close cleanly without hanging
                    async for _ in sse_stream.aiter_lines():
                        pass

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and is_daemon_process_alive(info2):
                await asyncio.sleep(0.05)

            assert not control_json_path(home).exists()
            assert not is_daemon_process_alive(info2)

            lock_check = DaemonLock(home)
            lock_check.acquire(timeout=2.0)
            lock_check.release()

            for log_file in logs_dir_path(home).glob("*.log*"):
                txt = log_file.read_text(encoding="utf-8", errors="replace")
                assert TEST_API_SECRET not in txt
                assert default_token not in txt
        finally:
            if is_daemon_process_alive(info2):
                await asyncio.to_thread(_taskkill_pid, info2.pid)
    finally:
        await provider.stop()


@pytest.mark.asyncio
async def test_phase4_acceptance_real_mutation_crash_and_resolve_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    home = tmp_path / "runtime_home"
    home.mkdir(parents=True, exist_ok=True)
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    _configure_mcp_recipes(home)

    monkeypatch.setenv("AGENT_RUNTIME_HOME", str(home))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "tests.support.file_keyring.FileKeyringBackend")
    monkeypatch.setenv("TEST_KEYRING_FILE", str(tmp_path / "keyring_store_mut.json"))

    monkeypatch.setattr("getpass.getpass", lambda _: TEST_API_SECRET)
    assert agentctl_main([
        "--runtime-home", str(home),
        "secrets", "set", "loopback_key", "--hosts", "127.0.0.1,localhost",
    ]) == 0

    provider = FakeLoopbackProvider()
    # First LLM call returns 25s mutating tool call test-fixture__slow
    provider.tool_to_call = ("test-fixture__slow", {"seconds": 25})
    await provider.start()

    try:
        info1 = await asyncio.to_thread(spawn_daemon_background, home)
        client = ControlClient(runtime_home=home)

        try:
            spec = _build_spec(
                provider.port,
                allowed_tools=[{"tool": "test-fixture", "operations": ["slow"]}],
            )
            created = await asyncio.to_thread(
                client.start_run, spec, {"m": 1}, workspace=str(ws), schemas=SCHEMAS
            )
            run_id = created["run_id"]

            # 1. Because slow has effect='write', run enters waiting_for_approval first
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                det_wait = await asyncio.to_thread(client.get_run, run_id)
                if det_wait["run"]["status"] == "waiting_for_approval":
                    break
                await asyncio.sleep(0.05)

            assert det_wait["run"]["status"] == "waiting_for_approval"

            # 2. Approve mutation — agent records tool.intent and starts slow(25s)
            await asyncio.to_thread(client.approve_run, run_id, comment="Approve write mutation")

            deadline = time.monotonic() + 15.0
            intent_recorded = False
            while time.monotonic() < deadline:
                evs = await asyncio.to_thread(client.get_events, run_id)
                if any(e["type"] == "tool.intent" for e in evs):
                    intent_recorded = True
                    break
                await asyncio.sleep(0.05)

            assert intent_recorded, "AgentHarness did not record tool.intent before timeout"

            # 3. Kill daemon via taskkill /F mid-execution of write tool
            await asyncio.to_thread(_taskkill_pid, info1.pid)
        finally:
            if is_daemon_process_alive(info1):
                await asyncio.to_thread(_taskkill_pid, info1.pid)

        # On retry, provider immediately returns final JSON without calling slow
        provider.tool_to_call = None

        # Start new daemon — detects open tool.intent and marks node indeterminate
        info2 = await asyncio.to_thread(spawn_daemon_background, home)
        try:
            det = await asyncio.to_thread(client.get_run, run_id)
            assert det["run"]["status"] == "waiting_for_approval"
            work_n = next(n for n in det["nodes"] if n["key"]["node_id"] == "work")
            assert work_n["status"] == "indeterminate"
            assert len(det["open_intents"]) == 1

            # Concurrent resolve race between two clients
            base_url = f"http://{info2.host}:{info2.port}"
            token = (home / "tokens" / "default.token").read_text(encoding="utf-8").strip()
            headers = {"Authorization": f"Bearer {token}"}

            async with httpx.AsyncClient(base_url=base_url, trust_env=False) as hc:
                r_a, r_b = await asyncio.gather(
                    hc.post(
                        f"/v1/runs/{run_id}/nodes/work/resolve",
                        json={"action": "retry", "comment": "Operator A retry"},
                        headers=headers,
                    ),
                    hc.post(
                        f"/v1/runs/{run_id}/nodes/work/resolve",
                        json={"action": "skip", "comment": "Operator B skip"},
                        headers=headers,
                    ),
                )

            assert sorted([r_a.status_code, r_b.status_code]) == [200, 409]

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                d_final = await asyncio.to_thread(client.get_run, run_id)
                if d_final["run"]["status"] == "succeeded":
                    break
                await asyncio.sleep(0.05)

            assert d_final["run"]["status"] == "succeeded"

            await asyncio.to_thread(
                agentctl_main, ["--runtime-home", str(home), "daemon", "stop", "--drain-timeout", "0.5"]
            )
        finally:
            if is_daemon_process_alive(info2):
                await asyncio.to_thread(_taskkill_pid, info2.pid)
    finally:
        await provider.stop()