import os
from pathlib import Path
import sys
from typing import cast
import pytest

from agent_runtime.common.ids import CallId, RunId, UuidIdGenerator
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.loop import AgentHarness
from agent_runtime.harness.tools import ToolDescriptor, ToolExecutionFailed
from agent_runtime.llm.contracts import (
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.mcp.contracts import McpRecipe
from agent_runtime.mcp.executor import McpToolExecutor
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.mcp.session import McpSession, McpTransportError
from agent_runtime.mcp.recipes import ResolvedRecipe


@pytest.fixture
def echo_recipe() -> McpRecipe:
    return McpRecipe(
        slug="test-fixture",
        version="1.0",
        command=sys.executable,
        args=("tests/fixtures/test_mcp_server.py",),
        operations={
            "echo": ToolEffect.read,
            "slow": ToolEffect.read,
            "big": ToolEffect.read,
            "fail_tool": ToolEffect.read,
            "append_log": ToolEffect.write,
            "crash": ToolEffect.read,
            "hostile": ToolEffect.read,
            "get_env_keys": ToolEffect.read,
        },
        max_result_bytes=1024 * 1024,
    )


@pytest.fixture
def resolved_echo(echo_recipe: McpRecipe) -> ResolvedRecipe:
    return ResolvedRecipe(recipe=echo_recipe, resolved_executable=Path(sys.executable))


@pytest.mark.asyncio
async def test_mcp_echo_success(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe):
    session = McpSession(resolved=resolved_echo)
    try:
        await session.start()
        executor = McpToolExecutor(lambda _: session, {echo_recipe.slug: echo_recipe})
        res = await executor.execute(CallId("c1"), echo_recipe.slug, "echo", {"text": "hello MCP"})
        assert res == "hello MCP"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_mcp_tool_failure_raises_execution_failed(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe):
    session = McpSession(resolved=resolved_echo)
    try:
        await session.start()
        executor = McpToolExecutor(lambda _: session, {echo_recipe.slug: echo_recipe})
        with pytest.raises(ToolExecutionFailed, match="fail_tool"):
            await executor.execute(CallId("c2"), echo_recipe.slug, "fail_tool", {})
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_mcp_result_size_limit_enforced(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe):
    strict_recipe = echo_recipe.model_copy(update={"max_result_bytes": 5000})
    strict_resolved = ResolvedRecipe(recipe=strict_recipe, resolved_executable=Path(sys.executable))

    session = McpSession(resolved=strict_resolved)
    try:
        await session.start()
        executor = McpToolExecutor(lambda _: session, {strict_recipe.slug: strict_recipe})
        with pytest.raises(ToolExecutionFailed, match="exceeded maximum allowed size"):
            await executor.execute(CallId("c3"), strict_recipe.slug, "big", {"size_bytes": 10000})
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_mcp_environment_isolation(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe, monkeypatch):
    monkeypatch.setenv("HOST_SUPER_SECRET_TOKEN", "super_secret_value")

    session = McpSession(resolved=resolved_echo)
    try:
        await session.start()
        executor = McpToolExecutor(lambda _: session, {echo_recipe.slug: echo_recipe})
        keys = await executor.execute(CallId("c4"), echo_recipe.slug, "get_env_keys", {})

        assert "PYTHONUTF8" in keys
        assert "HOST_SUPER_SECRET_TOKEN" not in keys, "Parent secret environment variable was leaked!"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_mcp_read_crash_retried_once(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe):
    sessions: list[McpSession] = []

    async def session_factory(_):
        s = McpSession(resolved=resolved_echo)
        await s.start()
        sessions.append(s)
        return s

    executor = McpToolExecutor(session_factory, {echo_recipe.slug: echo_recipe})

    try:
        with pytest.raises(McpTransportError):
            await executor.execute(CallId("c5"), echo_recipe.slug, "crash", {})

        assert len(sessions) == 2
        assert sessions[0].pid != sessions[1].pid
    finally:
        for s in sessions:
            await s.close()


@pytest.mark.asyncio
async def test_mcp_write_crash_never_retried(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe):
    write_recipe = echo_recipe.model_copy(
        update={"operations": {**echo_recipe.operations, "crash": ToolEffect.write}}
    )
    write_resolved = ResolvedRecipe(recipe=write_recipe, resolved_executable=Path(sys.executable))

    sessions: list[McpSession] = []

    async def session_factory(_):
        s = McpSession(resolved=write_resolved)
        await s.start()
        sessions.append(s)
        return s

    executor = McpToolExecutor(session_factory, {write_recipe.slug: write_recipe})

    try:
        with pytest.raises(McpTransportError):
            await executor.execute(CallId("c6"), write_recipe.slug, "crash", {})

        assert len(sessions) == 1
    finally:
        for s in sessions:
            await s.close()


@pytest.mark.asyncio
async def test_mcp_session_manager_run_isolation(resolved_echo: ResolvedRecipe, echo_recipe: McpRecipe, tmp_path):
    from agent_runtime.common.clock import SystemClock
    from agent_runtime.storage.database import open_storage
    from agent_runtime.storage.writer import TransactionContext

    async with open_storage(tmp_path, clock=SystemClock()) as storage:
        # Create linked records in spec_snapshots and runs
        def _seed_runs(tx: TransactionContext) -> None:
            dummy_hash = "a" * 64
            tx.conn.execute(
                "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING;",
                (dummy_hash, "{}", tx.now.isoformat()),
            )
            for r_id in ("run_1", "run_2"):
                tx.conn.execute(
                    "INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, created_at) VALUES (?, ?, ?, ?, ?, ?);",
                    (r_id, "test_pipeline", dummy_hash, "running", "{}", tx.now.isoformat()),
                )

        await storage.write(_seed_runs)

        manager = McpSessionManager(
            recipes={echo_recipe.slug: resolved_echo},
            storage=storage,
        )

        try:
            run1 = RunId("run_1")
            run2 = RunId("run_2")

            s1 = await manager.get_or_create_session(run1, echo_recipe.slug)
            s2 = await manager.get_or_create_session(run2, echo_recipe.slug)

            assert s1 is not s2
            assert s1.pid != s2.pid

            await manager.close_run_sessions(run1)
            assert s1.state.value in ("stopping", "stopped")
            assert s2.state.value == "ready"
        finally:
            await manager.close_all()
            
# tests/mcp/test_mcp_integration.py

# 8. INVARIANT #4: Write + Timeout leaves intent open
@pytest.mark.asyncio
async def test_mcp_write_timeout_preserves_intent_open(echo_recipe: McpRecipe, tmp_path: Path):
    from agent_runtime.common.clock import SystemClock
    from agent_runtime.engine.executors.base import NodeExecutionError
    from agent_runtime.harness.contracts import HarnessConfig
    from agent_runtime.storage.database import open_storage
    from agent_runtime.storage.repositories import tool_calls

    node_key = NodeKey.of(RunId("run_timeout_intent"), cast(SpecId, "worker_node"), 1)

    # Configure slow as a write-effect operation
    write_recipe = echo_recipe.model_copy(
        update={"operations": {**echo_recipe.operations, "slow": ToolEffect.write}}
    )
    resolved = ResolvedRecipe(recipe=write_recipe, resolved_executable=Path(sys.executable))

    class HangingWriteLLM:
        async def generate(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                model="m",
                tool_calls=(ToolCallMessage(id="c_hang", function=ToolCallFunction(name="test-fixture__slow", arguments={"seconds": 10})),),
            )

    async with open_storage(tmp_path, SystemClock()) as storage:
        def _seed(tx):
            h = "0" * 64
            tx.conn.execute(
                "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING;",
                (h, "{}", tx.now.isoformat()),
            )
            tx.conn.execute(
                "INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, pinned, created_at, started_at, finished_at, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (node_key.run_id, "p", h, "running", "{}", 0, tx.now.isoformat(), tx.now.isoformat(), None, None),
            )
            tx.conn.execute(
                "INSERT INTO node_executions (run_id, node_id, iteration, status, attempt, started_at, finished_at, retry_at, output, output_artifact, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (node_key.run_id, node_key.node_id, 1, "running", 1, tx.now.isoformat(), None, None, None, None, None),
            )
        await storage.write(_seed)

        session = McpSession(resolved=resolved)
        await session.start()

        executor = McpToolExecutor(lambda _: session, {write_recipe.slug: write_recipe})
        harness = AgentHarness(
            llm_adapter=HangingWriteLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            config=HarnessConfig(max_steps=2, tool_timeout_seconds=0.1),
        )

        try:
            with pytest.raises(NodeExecutionError):
                await harness.run(
                    key=node_key,
                    attempt=1,
                    model="m",
                    system_prompt="sys",
                    user_prompt="write",
                    allowed_tools=(AllowedTool(tool="test-fixture", operations=("slow",)),),
                    tool_descriptors={"test-fixture.slow": ToolDescriptor(tool="test-fixture", operation="slow", effect=ToolEffect.write)},
                    tool_executor=executor,
                    output_schema=None,
                )

            # Verify invariant: DB intent record remains in 'intent' status (not closed as failed)
            open_intents = await storage.read(lambda conn: tool_calls.open_tool_calls_for_node(conn, node_key))
            assert len(open_intents) == 1
            assert open_intents[0].call_id == "c_hang"
            assert open_intents[0].status.value == "intent"
        finally:
            await session.close()