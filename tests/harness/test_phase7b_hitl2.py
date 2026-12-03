from pathlib import Path
import pytest
import json
from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.nodes import ApprovalPolicyMode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.states import RunStatus
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.engine.engine import Engine
from agent_runtime.llm.contracts import (
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.mcp.contracts import McpRecipe, WorkingDirKind
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.mcp.recipes import ResolvedRecipe
from agent_runtime.storage.database import open_storage
from agent_runtime.validation.schema_resolver import SnapshotSchemaResolver
import sys

HITL_SCHEMAS = {
    "schemas/out.json": {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "detail": {"type": "string"},
        },
        "required": ["status", "detail"],
    }
}


def _make_hitl_spec(
    approval_mode: str = "strict",
    allow_ask_human: bool = False,
    with_fs_tool: bool = True,
) -> PipelineSpec:
    allowed = [{"tool": "fs", "operations": ["write_file"]}] if with_fs_tool else []
    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "hitl2_pipe", "name": "HITL 2.0 Pipeline", "version": 1},
        "default_llm_profile": "def",
        "llm_profiles": {
            "def": {"provider": "mock", "model": "m1", "credentials_ref": "c1"}
        },
        "agents": [
            {
                "id": "ag1",
                "profile": "dev",
                "allowed_tools": allowed,
            }
        ],
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "work",
                "type": "agent",
                "agent_id": "ag1",
                "output_schema": {"$ref": "schemas/out.json"},
                "config": {
                    "max_iterations": 5,
                    "approval_mode": approval_mode,
                    "allow_ask_human": allow_ask_human,
                },
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "work"},
            {"from": "work", "to": "out"},
        ],
    })


class AskHumanLLM:
    def __init__(self) -> None:
        self.step = 0
        self.last_tool_content = ""

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self.step += 1
        for m in req.messages:
            if m.role == "tool" and m.content:
                self.last_tool_content = m.content
        if self.step == 1:
            return LLMResponse(
                model=req.model,
                tool_calls=(
                    ToolCallMessage(
                        id="ask_1",
                        type="function",
                        function=ToolCallFunction(
                            name="runtime__ask_human",
                            arguments={"question": "Which DB should we use?", "options": ["SQLite", "Postgres"]},
                        ),
                    ),
                ),
            )
        return LLMResponse(
            model=req.model,
            content=json.dumps({"status": "answered", "detail": self.last_tool_content}),
        )


@pytest.mark.asyncio
async def test_hitl2_ask_human_tool_pauses_and_resumes_with_operator_reply(tmp_path: Path):
    spec = _make_hitl_spec(approval_mode="autonomous", allow_ask_human=True, with_fs_tool=False)
    resolver = SnapshotSchemaResolver(HITL_SCHEMAS)
    llm = AskHumanLLM()

    async with open_storage(tmp_path / "rt", SystemClock()) as storage:
        engine = Engine(storage, llm_adapter=llm, schema_resolver=resolver)
        run = await engine.start_run(spec, {"q": "db"}, wait=True)

        assert run.status == RunStatus.waiting_for_approval
        detail = await engine.get_run_detail(run.run_id)
        assert len(detail.pending_approvals) == 1
        assert detail.pending_approvals[0]["tool"] == "runtime"
        assert detail.pending_approvals[0]["operation"] == "ask_human"

        # Operator responds via feedback
        await engine.approve_run(
            run.run_id,
            feedback="Use SQLite in WAL mode",
            wait=True,
        )

        final_detail = await engine.get_run_detail(run.run_id)
        assert final_detail.run.status == RunStatus.succeeded
        assert "Use SQLite in WAL mode" in llm.last_tool_content


class SteerableWriteLLM:
    def __init__(self) -> None:
        self.step = 0
        self.seen_messages: list[str] = []

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self.step += 1
        for m in req.messages:
            if m.role == "tool" and m.content:
                self.seen_messages.append(m.content)
        if self.step == 1:
            return LLMResponse(
                model=req.model,
                tool_calls=(
                    ToolCallMessage(
                        id="write_1",
                        type="function",
                        function=ToolCallFunction(
                            name="fs__write_file",
                            arguments={"path": "draft.txt", "content": "INITIAL"},
                        ),
                    ),
                ),
            )
        return LLMResponse(
            model=req.model,
            content='{"status": "done", "detail": "completed"}',
        )


@pytest.mark.asyncio
async def test_hitl2_steering_feedback_and_modified_args(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    rt = tmp_path / "rt"
    resolver = SnapshotSchemaResolver(HITL_SCHEMAS)

    repo_root = Path(__file__).resolve().parents[2]
    server_script = repo_root / "scripts" / "file_mcp_server.py"
    recipe = McpRecipe(
        slug="fs",
        version="1.0.0",
        command=sys.executable,
        args=(str(server_script),),
        working_dir=WorkingDirKind.workspace,
        operations={"write_file": ToolEffect.write},
    )
    resolved = ResolvedRecipe(recipe=recipe, resolved_executable=Path(sys.executable))

    # 1. modified_args check: operator renames draft.txt to override.txt
    async with open_storage(rt / "db1", SystemClock()) as storage:
        mcp_mgr = McpSessionManager({"fs": resolved}, storage, workspace_dir=ws, storage_home=rt / "db1")
        llm1 = SteerableWriteLLM()
        engine = Engine(storage, llm_adapter=llm1, mcp_manager=mcp_mgr, schema_resolver=resolver, storage_home=rt / "db1")
        try:
            spec = _make_hitl_spec(approval_mode="strict")
            r1 = await engine.start_run(spec, {}, workspace=ws, wait=True)
            assert r1.status == RunStatus.waiting_for_approval

            await engine.approve_run(
                r1.run_id,
                modified_args={"path": "override.txt", "content": "MODIFIED_BY_HUMAN"},
                wait=True,
            )
            assert (ws / "override.txt").read_text(encoding="utf-8") == "MODIFIED_BY_HUMAN"
            assert not (ws / "draft.txt").exists()
        finally:
            await engine.shutdown()

    # 2. Steering feedback check: operator intercepts write and provides guidance
    async with open_storage(rt / "db2", SystemClock()) as storage:
        mcp_mgr = McpSessionManager({"fs": resolved}, storage, workspace_dir=ws, storage_home=rt / "db2")
        llm2 = SteerableWriteLLM()
        engine = Engine(storage, llm_adapter=llm2, mcp_manager=mcp_mgr, schema_resolver=resolver, storage_home=rt / "db2")
        try:
            spec = _make_hitl_spec(approval_mode="strict")
            r2 = await engine.start_run(spec, {}, workspace=ws, wait=True)
            assert r2.status == RunStatus.waiting_for_approval

            await engine.approve_run(
                r2.run_id,
                feedback="Skip writing draft.txt and finish immediately.",
                wait=True,
            )
            assert not (ws / "draft.txt").exists()
            assert any("Human Operator Steering Feedback" in m for m in llm2.seen_messages)
        finally:
            await engine.shutdown()