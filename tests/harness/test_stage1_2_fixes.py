import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import RunId, UuidIdGenerator
from agent_runtime.common.secrets import Secret
from agent_runtime.context.contracts import ContextBudgetConfig, ReactionKind, Turn, TurnReaction
from agent_runtime.context.estimator import HeuristicTokenEstimator
from agent_runtime.context.manager import compile_context
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.contracts.runtime import NodeExecution, NodeKey, Run
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.contracts import HarnessConfig
from agent_runtime.harness.loop import AgentHarness
from agent_runtime.harness.tools import ToolDescriptor
from agent_runtime.llm.contracts import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
    ToolDefinition,
)
from agent_runtime.llm.openai_compat import OpenAICompatAdapter
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import nodes, runs
from agent_runtime.tools import file_mcp_server
from agent_runtime.validation.schema_resolver import SnapshotSchemaResolver

SCHEMAS = {
    "out.json": {
        "type": "object",
        "properties": {"status": {"type": "string"}},
        "required": ["status"],
    }
}
SCHEMA_REF = SchemaRef.model_validate({"$ref": "out.json"})


@pytest.mark.asyncio
async def test_gemini_native_uses_structured_function_call_and_response() -> None:
    captured_payloads: list[dict[str, Any]] = []

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {}
    mock_resp.content = json.dumps({
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {"name": "fs__read", "args": {"path": "next.py"}},
                            "thoughtSignature": "sig_from_gemini_123",
                        }
                    ]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }).encode("utf-8")

    adapter = OpenAICompatAdapter(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        secret=Secret("AIzaTestSecretKey"),
        allowed_hosts=frozenset({"generativelanguage.googleapis.com"}),
    )

    async def fake_post(url: str, *, json: dict[str, Any], headers: dict[str, str]) -> Any:
        captured_payloads.append(json)
        return mock_resp

    adapter._client.post = AsyncMock(side_effect=fake_post)  # type: ignore[method-assign]

    req = LLMRequest(
        model="gemini-2.5-flash",
        messages=(
            ChatMessage(role="system", content="You are a coding agent."),
            ChatMessage(role="user", content="Check app.py"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=(
                    ToolCallMessage(
                        id="call_1",
                        type="function",
                        function=ToolCallFunction(name="fs__read", arguments={"path": "app.py"}),
                        thought_signature="prev_sig_abc",
                    ),
                ),
            ),
            ChatMessage(role="tool", tool_call_id="call_1", content="print('hello')"),
        ),
        tools=(
            ToolDefinition(
                name="fs__read",
                description="Read a file",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            ),
        ),
    )

    try:
        resp = await adapter.generate(req)
    finally:
        await adapter.aclose()

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].thought_signature == "sig_from_gemini_123"
    assert len(captured_payloads) == 1
    contents = captured_payloads[0]["contents"]
    model_turns = [c for c in contents if c["role"] == "model"]
    assert len(model_turns) == 1
    assert model_turns[0]["parts"][0] == {
        "functionCall": {"name": "fs__read", "args": {"path": "app.py"}},
        "thoughtSignature": "prev_sig_abc",
    }

    user_fn_resp_turns = [
        c for c in contents
        if c["role"] == "user" and any("functionResponse" in p for p in c["parts"])
    ]
    assert len(user_fn_resp_turns) == 1
    assert user_fn_resp_turns[0]["parts"][0] == {
        "functionResponse": {"name": "fs__read", "response": {"result": "print('hello')"}}
    }


@pytest.mark.asyncio
async def test_repetition_guard_allows_rerun_check_after_mutation(tmp_path: Path) -> None:
    run_id = RunId("run_rep_check")
    key = NodeKey.of(run_id, SpecId("coder"), 1)

    async with open_storage(tmp_path / "db", SystemClock()) as storage:
        now = SystemClock().now()

        def _init(tx: Any) -> None:
            tx.conn.execute(
                "INSERT INTO spec_snapshots (spec_hash, spec_json, schemas_json, created_at) VALUES (?, ?, ?, ?);",
                ("a" * 64, "{}", "{}", now.isoformat()),
            )
            runs.insert_run(
                tx.conn,
                Run(
                    run_id=run_id,
                    pipeline_id=SpecId("p1"),
                    spec_hash="a" * 64,
                    status=RunStatus.running,
                    input={},
                    created_at=now,
                ),
                "{}",
            )
            nodes.insert_node_execution(tx.conn, NodeExecution(key=key, status=NodeStatus.running, attempt=1))

        await storage.write(_init)

        executed_calls: list[tuple[str, dict[str, Any]]] = []

        class RecordingExecutor:
            async def execute(self, call_id: Any, tool: str, operation: str, args: dict[str, Any]) -> Any:
                executed_calls.append((operation, args))
                if operation == "run_check":
                    return {"status": "failed" if len(executed_calls) == 1 else "ok", "exit_code": 1 if len(executed_calls) == 1 else 0}
                return {"status": "patched"}

        responses = [
            LLMResponse(
                model="m",
                tool_calls=(
                    ToolCallMessage(
                        id="c1",
                        function=ToolCallFunction(name="fs__run_check", arguments={"command": "pytest"}),
                    ),
                ),
            ),
            LLMResponse(
                model="m",
                tool_calls=(
                    ToolCallMessage(
                        id="c2",
                        function=ToolCallFunction(
                            name="fs__patch",
                            arguments={"path": "app.py", "old_text": "x=1", "new_text": "x=2"},
                        ),
                    ),
                ),
            ),
            LLMResponse(
                model="m",
                tool_calls=(
                    ToolCallMessage(
                        id="c3",
                        function=ToolCallFunction(name="fs__run_check", arguments={"command": "pytest"}),
                    ),
                ),
            ),
            LLMResponse(model="m", content='{"status": "completed"}'),
        ]

        class ScriptedLLM:
            def __init__(self) -> None:
                self.idx = 0

            async def generate(self, request: LLMRequest) -> LLMResponse:
                r = responses[self.idx]
                self.idx += 1
                return r

        descriptors = {
            "fs.run_check": ToolDescriptor(tool=SpecId("fs"), operation="run_check", effect=ToolEffect.read),
            "fs.patch": ToolDescriptor(tool=SpecId("fs"), operation="patch", effect=ToolEffect.write),
        }
        allowed = (AllowedTool(tool=SpecId("fs"), operations=("run_check", "patch")),)

        harness = AgentHarness(
            llm_adapter=ScriptedLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            schema_resolver=SnapshotSchemaResolver(SCHEMAS),
            config=HarnessConfig(max_steps=10, detect_repetitions=True),
        )
        res = await harness.run(
            key=key,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="Fix tests",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=RecordingExecutor(),
            output_schema=SCHEMA_REF,
        )
        assert res == {"status": "completed"}
        assert [op for op, _ in executed_calls] == ["run_check", "patch", "run_check"]


@pytest.mark.asyncio
async def test_file_mcp_server_edit_lines_delete_move_and_no_scaffold_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(file_mcp_server.ROOT_DIR_ENV, str(tmp_path))

    # 1. pyproject.toml and small contract.json are no longer blocked
    w1 = json.loads(await file_mcp_server.write_file("pyproject.toml", '[project]\nname = "demo"\n'))
    assert w1["status"] == "ok"

    w2 = json.loads(await file_mcp_server.write_file("contract.json", '{"api_endpoints": ["/health"]}'))
    assert w2["status"] == "ok"

    # 2. edit_lines replaces exact line range
    await file_mcp_server.write_file("app.py", "a = 1\nb = 2\nc = 3\n")
    ed = json.loads(await file_mcp_server.edit_lines("app.py", 2, 2, "b = 20"))
    assert ed["status"] == "edited"
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "a = 1\nb = 20\nc = 3\n"

    # 3. move_file and delete_file work safely within workspace
    mv = json.loads(await file_mcp_server.move_file("app.py", "src/app.py"))
    assert mv["status"] == "moved"
    assert not (tmp_path / "app.py").exists()
    assert (tmp_path / "src/app.py").is_file()

    dl = json.loads(await file_mcp_server.delete_file("src/app.py"))
    assert dl["status"] == "deleted"
    assert not (tmp_path / "src/app.py").exists()


def test_context_manager_keeps_recent_write_file_content() -> None:
    big_code = "\n".join(f"def fn_{i}(): return {i}" for i in range(80))
    assert len(big_code) > 1500

    turns = tuple(
        Turn(
            step=i + 1,
            assistant_message=ChatMessage(
                role="assistant",
                tool_calls=(
                    ToolCallMessage(
                        id=f"c_{i}",
                        function=ToolCallFunction(
                            name="fs__write_file",
                            arguments={"path": f"file_{i}.py", "content": big_code},
                        ),
                    ),
                ),
            ),
            reactions=(
                TurnReaction(
                    call_id=f"c_{i}",
                    kind=ReactionKind.tool_result,
                    tool_name="fs",
                    content='{"status": "ok"}',
                ),
            ),
        )
        for i in range(6)
    )

    compiled = compile_context(
        budget_config=ContextBudgetConfig(context_window=65536, reserved_response_tokens=2048),
        estimator=HeuristicTokenEstimator(),
        system_prompt="sys",
        task_prompt="task",
        turns=turns,
    )
    assistant_msgs = [m for m in compiled.messages if m.role == "assistant"]
    # First 2 turns (oldest) should be compacted; last 4 turns should keep full code
    assert "persisted to disk" in str(assistant_msgs[0].tool_calls[0].function.arguments["content"])
    assert "persisted to disk" in str(assistant_msgs[1].tool_calls[0].function.arguments["content"])
    assert assistant_msgs[2].tool_calls[0].function.arguments["content"] == big_code
    assert assistant_msgs[5].tool_calls[0].function.arguments["content"] == big_code
