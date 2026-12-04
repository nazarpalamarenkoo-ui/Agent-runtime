import asyncio
import json
from pathlib import Path
import sys
import time
import httpx
import pytest

from agent_runtime.cli.client import ControlClient, ExitCode
from agent_runtime.cli.main import main as agentctl_main
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.daemon.discovery import read_control_file
from agent_runtime.daemon.lifecycle import DaemonServer
from agent_runtime.daemon.paths import control_json_path, mcp_recipes_path, tokens_dir_path
from agent_runtime.llm.contracts import (
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)


def _setup_write_pipeline_and_recipe(base_dir: Path, home: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    fixture_server = repo_root / "tests" / "fixtures" / "test_mcp_server.py"

    # Configure echo operation with write effect so it requires human approval
    recipes_data = {
        "schema_version": 1,
        "recipes": {
            "writer": {
                "slug": "writer",
                "version": "1.0.0",
                "command": sys.executable,
                "args": [str(fixture_server)],
                "env": {},
                "working_dir": "none",
                "operations": {
                    "echo": ToolEffect.write.value,
                },
                "startup_timeout_seconds": 10.0,
                "tool_timeout_seconds": 10.0,
                "shutdown_timeout_seconds": 3.0,
                "max_result_bytes": 65536,
                "max_concurrent_calls": 2,
            }
        },
    }
    mcp_recipes_path(home).write_text(json.dumps(recipes_data, indent=2), encoding="utf-8")

    schemas_dir = base_dir / "schemas"
    schemas_dir.mkdir(parents=True, exist_ok=True)
    (schemas_dir / "out.json").write_text(
        json.dumps({
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
            "additionalProperties": False,
        }),
        encoding="utf-8",
    )

    pipe_file = base_dir / "write_pipeline.json"
    pipe_file.write_text(
        json.dumps({
            "schema_version": 1,
            "pipeline": {"id": "write_pipe", "name": "Write Approval Pipe", "version": 1},
            "default_llm_profile": "def",
            "llm_profiles": {
                "def": {"provider": "mock", "model": "m1", "credentials_ref": "c1"}
            },
            "agents": [{
                "id": "dev",
                "profile": "developer",
                "allowed_tools": [{"tool": "writer", "operations": ["echo"]}],
            }],
            "nodes": [
                {"id": "inp", "type": "input"},
                {
                    "id": "work",
                    "type": "agent",
                    "agent_id": "dev",
                    "output_schema": {"$ref": "schemas/out.json"},
                    "config": {"approval_mode": "strict"},
                },
                {"id": "out", "type": "output"},
            ],
            "edges": [
                {"from": "inp", "to": "work"},
                {"from": "work", "to": "out"},
            ],
        }),
        encoding="utf-8",
    )
    return pipe_file


class WriteProposingLLM:
    def __init__(self) -> None:
        self.step1_calls = 0
        self.step2_calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        has_approved_result = any(
            m.role == "tool" and "APPROVED_WRITE_PAYLOAD" in (m.content or "")
            for m in request.messages
        )
        if not has_approved_result:
            self.step1_calls += 1
            return LLMResponse(
                model=request.model,
                tool_calls=(
                    ToolCallMessage(
                        id="call_write_file_1",
                        type="function",
                        function=ToolCallFunction(
                            name="writer__echo",
                            arguments={"text": "APPROVED_WRITE_PAYLOAD"},
                        ),
                    ),
                ),
                finish_reason="tool_calls",
            )
        self.step2_calls += 1
        return LLMResponse(
            model=request.model,
            content='{"status": "written_after_approval"}',
            finish_reason="stop",
        )


@pytest.mark.asyncio
async def test_write_tool_waits_for_approval_survives_restart_and_resumes_on_approve(tmp_path: Path):
    home = tmp_path / "daemon_home"
    home.mkdir(parents=True, exist_ok=True)
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)

    pipe_file = _setup_write_pipeline_and_recipe(tmp_path, home)
    llm = WriteProposingLLM()

    # 1. Start Daemon #1
    server1 = DaemonServer(runtime_home=home, is_daemon_process=False, llm_adapter=llm)
    serve_task1 = asyncio.create_task(server1.serve())

    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not control_json_path(home).exists():
            await asyncio.sleep(0.05)

        # Run via CLI with --wait -> should pause in waiting_for_approval and return exit code 4
        rc_wait = await asyncio.to_thread(
            agentctl_main,
            [
                "--runtime-home", str(home),
                "run", str(pipe_file),
                "--workspace", str(ws),
                "--run-id", "run_app_1",
                "--wait",
            ],
        )
        assert rc_wait == ExitCode.HUMAN_ATTENTION_REQUIRED
        assert llm.step1_calls == 1
        assert llm.step2_calls == 0

        client = ControlClient(runtime_home=home)
        det = await asyncio.to_thread(client.get_run, "run_app_1")
        assert det["run"]["status"] == "waiting_for_approval"
        assert len(det["pending_approvals"]) == 1
        pending = det["pending_approvals"][0]
        assert pending["call_id"] == "call_write_file_1"
        assert pending["tool"] == "writer"
        assert pending["operation"] == "echo"
        assert pending["effect"] == "write"
        assert pending["arguments"] == {"text": "APPROVED_WRITE_PAYLOAD"}

        # Verify tool call has not executed yet
        evs_before = await asyncio.to_thread(client.get_events, "run_app_1")
        assert not any(e["type"] == "tool.intent" for e in evs_before)

        # 2. Stop Daemon #1 (simulate restart during waiting_for_approval)
        server1.request_shutdown(drain_timeout=0.2)
        await asyncio.wait_for(serve_task1, timeout=5.0)
    finally:
        if not serve_task1.done():
            server1.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task1, return_exceptions=True)

    # 3. Start Daemon #2 after restart — action must NOT auto-execute
    server2 = DaemonServer(runtime_home=home, is_daemon_process=False, llm_adapter=llm)
    serve_task2 = asyncio.create_task(server2.serve())

    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not control_json_path(home).exists():
            await asyncio.sleep(0.05)

        await asyncio.sleep(0.2)
        det_after_restart = await asyncio.to_thread(client.get_run, "run_app_1")
        assert det_after_restart["run"]["status"] == "waiting_for_approval"
        evs_restart = await asyncio.to_thread(client.get_events, "run_app_1")
        assert not any(e["type"] == "tool.intent" for e in evs_restart)

        # 4. Approve action via CLI: agentctl runs approve run_app_1 --wait
        rc_approve = await asyncio.to_thread(
            agentctl_main,
            [
                "--runtime-home", str(home),
                "runs", "approve", "run_app_1",
                "--comment", "Approved by operator",
                "--wait",
            ],
        )
        assert rc_approve == ExitCode.OK

        # Verify step 1 LLM was not called again (resumed from checkpoint) and tool executed
        assert llm.step1_calls == 1
        assert llm.step2_calls == 1

        final_det = await asyncio.to_thread(client.get_run, "run_app_1")
        assert final_det["run"]["status"] == "succeeded"
        assert final_det["output"] == {"status": "written_after_approval"}

        evs_after = await asyncio.to_thread(client.get_events, "run_app_1")
        assert any(e["type"] == "approval.approved" for e in evs_after)
        assert any(e["type"] == "tool.intent" for e in evs_after)
        assert any(e["type"] == "tool.result" for e in evs_after)

        server2.request_shutdown(drain_timeout=0.2)
        await asyncio.wait_for(serve_task2, timeout=5.0)
    finally:
        if not serve_task2.done():
            server2.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task2, return_exceptions=True)


@pytest.mark.asyncio
async def test_write_tool_reject_and_concurrent_approve_reject_race(tmp_path: Path):
    home = tmp_path / "daemon_home_rej"
    home.mkdir(parents=True, exist_ok=True)
    ws = tmp_path / "workspace_rej"
    ws.mkdir(parents=True, exist_ok=True)

    pipe_file = _setup_write_pipeline_and_recipe(tmp_path, home)
    llm = WriteProposingLLM()

    server = DaemonServer(runtime_home=home, is_daemon_process=False, llm_adapter=llm)
    serve_task = asyncio.create_task(server.serve())

    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not control_json_path(home).exists():
            await asyncio.sleep(0.05)

        # 1. Start Run #1 -> enters waiting_for_approval
        rc1 = await asyncio.to_thread(
            agentctl_main,
            [
                "--runtime-home", str(home),
                "run", str(pipe_file),
                "--workspace", str(ws),
                "--run-id", "run_rej_1",
                "--wait",
            ],
        )
        assert rc1 == ExitCode.HUMAN_ATTENTION_REQUIRED

        # Reject via CLI -> exit code 3 (RUN_FAILED)
        rc_rej = await asyncio.to_thread(
            agentctl_main,
            [
                "--runtime-home", str(home),
                "runs", "reject", "run_rej_1",
                "--comment", "Unsafe file write",
            ],
        )
        assert rc_rej == ExitCode.RUN_FAILED

        client = ControlClient(runtime_home=home)
        det1 = await asyncio.to_thread(client.get_run, "run_rej_1")
        assert det1["run"]["status"] == "failed"
        assert det1["error"]["code"] == "policy_denied"
        assert "Unsafe file write" in det1["error"]["message"]

        evs_rej = await asyncio.to_thread(client.get_events, "run_rej_1")
        assert not any(e["type"] == "tool.intent" for e in evs_rej)

        # 2. Start Run #2 to test approve vs reject race
        rc2 = await asyncio.to_thread(
            agentctl_main,
            [
                "--runtime-home", str(home),
                "run", str(pipe_file),
                "--workspace", str(ws),
                "--run-id", "run_race_2",
                "--wait",
            ],
        )
        assert rc2 == ExitCode.HUMAN_ATTENTION_REQUIRED

        info = read_control_file(home)
        assert info is not None
        base_url = f"http://{info.host}:{info.port}"
        token = (tokens_dir_path(home) / "default.token").read_text(encoding="utf-8").strip()
        headers = {"Authorization": f"Bearer {token}"}

        async with httpx.AsyncClient(base_url=base_url, trust_env=False) as hc:
            r_app, r_rej = await asyncio.gather(
                hc.post(
                    "/v1/runs/run_race_2/approve",
                    json={"comment": "Operator 1 approves"},
                    headers=headers,
                ),
                hc.post(
                    "/v1/runs/run_race_2/reject",
                    json={"comment": "Operator 2 rejects"},
                    headers=headers,
                ),
            )

        assert sorted([r_app.status_code, r_rej.status_code]) == [200, 409]

        server.request_shutdown(drain_timeout=0.2)
        await asyncio.wait_for(serve_task, timeout=5.0)
    finally:
        if not serve_task.done():
            server.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task, return_exceptions=True)