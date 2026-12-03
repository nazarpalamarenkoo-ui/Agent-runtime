import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agent_runtime.common.clock import SystemClock, SystemSleeper
from agent_runtime.contracts.agent import AgentInstanceSpec, LLMProfile
from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import (
    AgentNode,
    AgentNodeConfig,
    InputNode,
    OutputNode,
    RetryPolicy,
    SchemaRef,
)
from agent_runtime.contracts.pipeline import PipelineMeta, PipelineSpec
from agent_runtime.contracts.runtime import NodeExecution, NodeKey, Run
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.engine.config import EngineConfig
from agent_runtime.engine.engine import Engine
from agent_runtime.engine.runner import RunnerStateError, RunRunner
from agent_runtime.llm.contracts import LLMError, LLMRequest, LLMResponse
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import nodes as node_repo
from agent_runtime.storage.repositories import runs as run_repo
from tests.support.fake_llm import DictSchemaResolver, FakeClock, FakeLLMAdapter, FakeSleeper

SCHEMA_REF = SchemaRef.model_validate({"$ref": "schemas/dummy.json"})
SCHEMAS = {
    "schemas/dummy.json": {
        "type": "object",
        "properties": {"val": {"type": "string"}},
        "required": ["val"],
    }
}


def make_resilience_spec(parallel: bool = False, retry_delay: float = 0.01) -> PipelineSpec:
    nodes = [
        InputNode(id="inp", type="input"),
        AgentNode(
            id="agent_1",
            type="agent",
            agent_id="ag1",
            output_schema=SCHEMA_REF,
            config=AgentNodeConfig(timeout_seconds=5.0),
            retry=RetryPolicy(max_attempts=2, delay_seconds=retry_delay),
        ),
    ]
    edges = [EdgeSpec.model_validate({"from": "inp", "to": "agent_1"})]

    if parallel:
        nodes.append(
            AgentNode(
                id="agent_2",
                type="agent",
                agent_id="ag1",
                output_schema=SCHEMA_REF,
                config=AgentNodeConfig(timeout_seconds=5.0),
            )
        )
        nodes.append(OutputNode(id="out_1", type="output"))
        nodes.append(OutputNode(id="out_2", type="output"))
        edges.append(EdgeSpec.model_validate({"from": "inp", "to": "agent_2"}))
        edges.append(EdgeSpec.model_validate({"from": "agent_1", "to": "out_1"}))
        edges.append(EdgeSpec.model_validate({"from": "agent_2", "to": "out_2"}))
    else:
        nodes.append(OutputNode(id="out", type="output"))
        edges.append(EdgeSpec.model_validate({"from": "agent_1", "to": "out"}))

    return PipelineSpec(
        schema_version=1,
        pipeline=PipelineMeta(id="p_resilience", name="Resilience", version=1),
        default_llm_profile="p1",
        llm_profiles={"p1": LLMProfile(provider="mock", model="m", credentials_ref="c")},
        agents=(AgentInstanceSpec(id="ag1", profile="prof"),),
        nodes=tuple(nodes),
        edges=tuple(edges),
    )


@pytest.mark.asyncio
async def test_uncaught_task_exception_does_not_deadlock(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        class CrashingLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                raise ZeroDivisionError("Catastrophic bug inside adapter")

        engine = Engine(
            storage,
            llm_adapter=CrashingLLM(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )
        spec = make_resilience_spec()

        run = await engine.start_run(spec, {"val": "ok"})
        assert run.status == RunStatus.failed
        assert run.error is not None
        assert run.error.code == ErrorCode.internal_error


@pytest.mark.asyncio
async def test_cancellation_during_long_retry_wait_is_immediate(tmp_path: Path) -> None:
    clock = SystemClock()
    sleeper = SystemSleeper()

    async with open_storage(tmp_path, clock) as storage:
        fake_llm = FakeLLMAdapter([LLMError(ErrorCode.llm_rate_limit, "Rate limited")])
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=DictSchemaResolver(SCHEMAS),
            clock=clock,
            sleeper=sleeper,
        )
        spec = make_resilience_spec(retry_delay=60.0)

        run = await engine.start_run(spec, {"val": "ok"}, wait=False)

        for _ in range(50):
            node_agent = await storage.read(
                lambda c: node_repo.get_node(c, NodeKey.of(run.run_id, "agent_1", 1))
            )
            if node_agent and node_agent.status == NodeStatus.retry_wait:
                break
            await asyncio.sleep(0.02)

        start_time = asyncio.get_running_loop().time()
        await engine.cancel_run(run.run_id)
        final_run = await engine.wait_for_run(run.run_id)
        duration = asyncio.get_running_loop().time() - start_time

        assert final_run.status == RunStatus.cancelled
        assert duration < 1.0, f"Cancellation took {duration}s, must be < 1s!"


@pytest.mark.asyncio
async def test_resume_run_on_waiting_for_approval_returns_immediately(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        spec = make_resilience_spec()
        engine1 = Engine(storage, llm_adapter=FakeLLMAdapter(), schema_resolver=DictSchemaResolver(SCHEMAS))
        run = await engine1.start_run(spec, {"val": "ok"}, wait=False)

        await storage.write(
            lambda tx: tx.conn.execute(
                "UPDATE runs SET status = 'waiting_for_approval' WHERE run_id = ?",
                (run.run_id,),
            )
        )
        await engine1.shutdown()

        engine2 = Engine(storage, llm_adapter=FakeLLMAdapter(), schema_resolver=DictSchemaResolver(SCHEMAS))
        resumed = await engine2.resume_run(run.run_id, wait=True)
        assert resumed.status == RunStatus.waiting_for_approval


@pytest.mark.asyncio
async def test_running_node_without_task_fails_run_as_state_error(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        spec = make_resilience_spec()
        engine1 = Engine(storage, llm_adapter=FakeLLMAdapter(), schema_resolver=DictSchemaResolver(SCHEMAS))
        run = await engine1.start_run(spec, {"val": "ok"}, wait=False)

        await storage.write(
            lambda tx: tx.conn.execute(
                "UPDATE node_executions SET status = 'running' WHERE run_id = ? AND node_id = 'agent_1'",
                (run.run_id,),
            )
        )
        await engine1.shutdown()

        engine2 = Engine(storage, llm_adapter=FakeLLMAdapter(), schema_resolver=DictSchemaResolver(SCHEMAS))

        with pytest.raises(RunnerStateError, match="recover_all"):
            await engine2.resume_run(run.run_id, wait=True)

        db_run = await storage.read(lambda c: run_repo.get_run(c, run.run_id))
        assert db_run is not None
        assert db_run.status == RunStatus.running


@pytest.mark.asyncio
async def test_parallel_fail_fast_cancels_hanging_branch_without_dangling_tasks(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        class BranchingLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                if request.metadata.get("node_id") == "agent_1":
                    raise LLMError(ErrorCode.llm_auth_error, "Auth failed immediately")
                await asyncio.sleep(100.0)
                return LLMResponse(content='{"val": "ok"}', model="m")

        engine = Engine(
            storage,
            llm_adapter=BranchingLLM(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
            config=EngineConfig(max_parallel_nodes=4),
        )
        spec = make_resilience_spec(parallel=True)

        run = await engine.start_run(spec, {"val": "test"}, wait=True)
        assert run.status == RunStatus.failed

        all_tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert not any("RunRunner._execute_node" in str(t) for t in all_tasks)


@pytest.mark.asyncio
async def test_socket_timeout_maps_to_llm_timeout(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        class SocketTimeoutLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                raise TimeoutError("Socket connect timeout to provider")

        engine = Engine(
            storage,
            llm_adapter=SocketTimeoutLLM(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )
        spec = make_resilience_spec()

        run = await engine.start_run(spec, {"val": "ok"}, wait=True)
        assert run.status == RunStatus.failed
        assert run.error is not None
        assert run.error.code == ErrorCode.llm_timeout


@pytest.mark.asyncio
async def test_cancel_immediately_after_start_does_not_leak_tasks(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        engine = Engine(
            storage,
            llm_adapter=FakeLLMAdapter(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )
        spec = make_resilience_spec()

        run = await engine.start_run(spec, {"val": "ok"}, wait=False)
        await engine.cancel_run(run.run_id)
        final_run = await engine.wait_for_run(run.run_id)

        assert final_run.status == RunStatus.cancelled

        active = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert not any("RunRunner" in str(t) for t in active)