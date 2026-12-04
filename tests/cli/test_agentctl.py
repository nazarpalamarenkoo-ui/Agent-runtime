import asyncio
import json
from pathlib import Path
import sys
import pytest

from agent_runtime.cli.client import ExitCode
from agent_runtime.cli.main import main as agentctl_main
from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import CallId, RunId
from agent_runtime.common.secrets import KeyringSecretStore
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.events import Actor
from agent_runtime.contracts.pipeline import PipelineSpec, canonical_json, compute_spec_hash
from agent_runtime.contracts.runtime import NodeKey, Run
from agent_runtime.contracts.states import NodeTrigger, RunStatus, RunTrigger
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolCallStatus, ToolEffect
from agent_runtime.daemon.lifecycle import DaemonServer
from agent_runtime.daemon.paths import control_json_path, mcp_recipes_path
from agent_runtime.llm.contracts import LLMError, LLMRequest, LLMResponse
from agent_runtime.mcp.recipes import load_mcp_recipes_file
from agent_runtime.storage.repositories import tool_calls
from agent_runtime.storage.transitions import apply_node_transition, apply_run_transition, create_run


def _write_sample_pipeline(base_dir: Path) -> Path:
    schemas_dir = base_dir / "schemas"
    schemas_dir.mkdir(parents=True, exist_ok=True)
    (schemas_dir / "out.json").write_text(
        json.dumps({
            "type": "object",
            "properties": {"ans": {"type": "string"}},
            "required": ["ans"],
            "additionalProperties": False,
        }),
        encoding="utf-8",
    )
    pipe_file = base_dir / "pipeline.json"
    pipe_file.write_text(
        json.dumps({
            "schema_version": 1,
            "pipeline": {"id": "cli_pipe", "name": "CLI Pipe", "version": 1},
            "default_llm_profile": "def",
            "llm_profiles": {
                "def": {"provider": "mock", "model": "m1", "credentials_ref": "c1"}
            },
            "agents": [{"id": "ag", "profile": "assistant"}],
            "nodes": [
                {"id": "inp", "type": "input"},
                {
                    "id": "work",
                    "type": "agent",
                    "agent_id": "ag",
                    "output_schema": {"$ref": "schemas/out.json"},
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


def test_agentctl_pipeline_validate_offline_and_no_autostart(tmp_path: Path):
    pipe_file = _write_sample_pipeline(tmp_path)

    rc_ok = agentctl_main(["pipeline", "validate", str(pipe_file)])
    assert rc_ok == ExitCode.OK

    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"schema_version": 1, "nodes": []}', encoding="utf-8")
    rc_bad = agentctl_main(["pipeline", "validate", str(bad_file)])
    assert rc_bad == ExitCode.ERROR

    empty_home = tmp_path / "no_daemon_home"
    rc_down = agentctl_main([
        "--runtime-home", str(empty_home),
        "run", str(pipe_file),
    ])
    assert rc_down == ExitCode.DAEMON_UNAVAILABLE


def test_agentctl_mcp_add_dash_y_preserved_and_hash_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()

    # Server args without '--' must be rejected
    rc_no_sep = agentctl_main([
        "--runtime-home", str(home),
        "mcp", "add", "py_tool", "python", "-y", "pkg",
    ])
    assert rc_no_sep == ExitCode.ERROR

    # With '-- -y pkg': user answers 'n' -> confirmation not bypassed, returns exit code 1
    prompt_called = False

    def _reject_input(_prompt: str) -> str:
        nonlocal prompt_called
        prompt_called = True
        return "n"

    monkeypatch.setattr("builtins.input", _reject_input)
    rc_no = agentctl_main([
        "--runtime-home", str(home),
        "mcp", "add", "py_tool", "python", "--", "-y", "pkg",
    ])
    assert prompt_called is True
    assert rc_no == ExitCode.ERROR

    # User answers 'y' -> recipe saved with '-y' in args, absolute path, and SHA-256
    monkeypatch.setattr("builtins.input", lambda _: "y")
    rc_yes = agentctl_main([
        "--runtime-home", str(home),
        "mcp", "add", "py_tool", "python", "--operations", "ping:read", "--", "-y", "pkg",
    ])
    assert rc_yes == ExitCode.OK

    recipes_file = mcp_recipes_path(home)
    saved_data = json.loads(recipes_file.read_text(encoding="utf-8"))
    rec = saved_data["recipes"]["py_tool"]
    assert rec["args"] == ["-y", "pkg"]
    assert Path(rec["command"]).is_absolute()
    assert len(rec["content_hash"]) == 64

    # Reject recipe loading when content_hash does not match actual binary
    saved_data["recipes"]["py_tool"]["content_hash"] = "0" * 64
    recipes_file.write_text(json.dumps(saved_data), encoding="utf-8")
    load_res = load_mcp_recipes_file(recipes_file)
    assert not load_res.ok
    assert "SHA-256" in load_res.report.errors[0].message


@pytest.mark.asyncio
async def test_agentctl_exit_codes_follow_revoke_and_secret_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    home = tmp_path / "daemon_home"
    ws = tmp_path / "workspace"
    ws.mkdir()
    pipe_file = _write_sample_pipeline(tmp_path)

    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "tests.support.file_keyring.FileKeyringBackend")
    monkeypatch.setenv("TEST_KEYRING_FILE", str(tmp_path / "keyring.json"))

    class SwitchableLLM:
        def __init__(self) -> None:
            self.fail_mode = False

        async def generate(self, request: LLMRequest) -> LLMResponse:
            if self.fail_mode:
                raise LLMError(ErrorCode.llm_auth_error, "Invalid key")
            return LLMResponse(model=request.model, content='{"ans": "cli_ok"}')

    llm = SwitchableLLM()
    server = DaemonServer(runtime_home=home, is_daemon_process=False, llm_adapter=llm)
    serve_task = asyncio.create_task(server.serve())

    try:
        for _ in range(100):
            if control_json_path(home).exists():
                break
            await asyncio.sleep(0.05)

        # 1. run --follow (live SSE stream until completion) -> exit 0
        rc_follow = await asyncio.to_thread(
            agentctl_main,
            ["--runtime-home", str(home), "run", str(pipe_file), "--workspace", str(ws), "--run-id", "run_fol_1", "--follow"],
        )
        assert rc_follow == ExitCode.OK

        # 2. runs events --follow on completed run -> exit 0
        rc_ev_fol = await asyncio.to_thread(
            agentctl_main,
            ["--runtime-home", str(home), "runs", "events", "run_fol_1", "--follow"],
        )
        assert rc_ev_fol == ExitCode.OK

        # 3. run --wait on failed run -> exit 3 (RUN_FAILED)
        llm.fail_mode = True
        rc_run_fail = await asyncio.to_thread(
            agentctl_main,
            ["--runtime-home", str(home), "run", str(pipe_file), "--workspace", str(ws), "--wait"],
        )
        assert rc_run_fail == ExitCode.RUN_FAILED
        llm.fail_mode = False

        # 4. Indeterminate state via repositories -> exit 4
        assert server.storage is not None
        spec = PipelineSpec.model_validate_json(pipe_file.read_text(encoding="utf-8"))
        spec_str = canonical_json(spec)
        spec_hash = compute_spec_hash(spec_str)
        now = SystemClock().now()
        indet_id = RunId("run_cli_indet_repo")

        await create_run(
            server.storage,
            Run(
                run_id=indet_id,
                pipeline_id=spec.pipeline.id,
                spec_hash=spec_hash,
                status=RunStatus.created,
                input={},
                workspace=str(ws),
                created_at=now,
            ),
            spec,
            now=now,
        )
        await apply_run_transition(server.storage, indet_id, RunTrigger.started, Actor.engine, now=now)
        work_k = NodeKey.of(indet_id, SpecId("work"), 1)
        await apply_node_transition(server.storage, work_k, NodeTrigger.dependencies_satisfied, Actor.engine, now=now)
        await apply_node_transition(server.storage, work_k, NodeTrigger.started, Actor.engine, now=now)
        await tool_calls.record_tool_intent(
            server.storage.writer,
            ToolCallRecord(
                call_id=CallId("c_indet"),
                run_id=indet_id,
                node_id=SpecId("work"),
                iteration=1,
                attempt=1,
                tool=SpecId("fs"),
                operation="write",
                effect=ToolEffect.write,
                status=ToolCallStatus.intent,
                intent_at=now,
            ),
            now=now,
        )
        await apply_node_transition(server.storage, work_k, NodeTrigger.crash_with_intent, Actor.recovery, now=now)
        await apply_run_transition(server.storage, indet_id, RunTrigger.approval_requested, Actor.recovery, now=now)

        rc_insp_4 = await asyncio.to_thread(
            agentctl_main,
            ["--runtime-home", str(home), "runs", "inspect", indet_id],
        )
        assert rc_insp_4 == ExitCode.HUMAN_ATTENTION_REQUIRED

        # 5. Guard against self-revoke and revoking default without --force
        rc_self_rev = await asyncio.to_thread(
            agentctl_main, ["--runtime-home", str(home), "clients", "revoke", "default"]
        )
        assert rc_self_rev == ExitCode.ERROR

        await asyncio.to_thread(
            agentctl_main, ["--runtime-home", str(home), "clients", "add", "admin_cli"]
        )
        # Attempt to revoke default as admin_cli without --force -> exit 1
        rc_def_no_force = await asyncio.to_thread(
            agentctl_main,
            ["--runtime-home", str(home), "--client", "admin_cli", "clients", "revoke", "default"],
        )
        assert rc_def_no_force == ExitCode.ERROR

        # 6. Secret rotation via secrets set invalidates daemon adapter cache
        assert server.engine is not None
        server.engine.adapter_factory.cache[("mock", None, "c1")] = llm  # type: ignore[assignment]
        assert len(server.engine.adapter_factory.cache) == 1

        monkeypatch.setattr("getpass.getpass", lambda _: "sk-rotated-key-999999999999")
        rc_sec = await asyncio.to_thread(
            agentctl_main,
            ["--runtime-home", str(home), "secrets", "set", "c1", "--hosts", "127.0.0.1"],
        )
        assert rc_sec == ExitCode.OK
        assert len(server.engine.adapter_factory.cache) == 0

        # 7. Graceful daemon shutdown
        rc_stop = await asyncio.to_thread(
            agentctl_main, ["--runtime-home", str(home), "daemon", "stop", "--drain-timeout", "0.2"]
        )
        assert rc_stop == ExitCode.OK
        await asyncio.wait_for(serve_task, timeout=5.0)
    finally:
        if not serve_task.done():
            server.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task, return_exceptions=True)