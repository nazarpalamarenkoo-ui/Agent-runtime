import asyncio
from pathlib import Path

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.engine.config import EngineConfig
from agent_runtime.engine.engine import Engine
from agent_runtime.llm.contracts import LLMError
from agent_runtime.state_machine.replay import fold_node_events
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import events as event_repo
from agent_runtime.storage.repositories import nodes as node_repo
from tests.support.fake_llm import (
    DictSchemaResolver,
    FakeClock,
    FakeLLMAdapter,
    FakeSleeper,
)

SCHEMAS = {
    "schemas/output.json": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    }
}


def make_pipeline(agent_timeout: float = 5.0) -> PipelineSpec:
    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {
            "id": "linear_pipe",
            "name": "Linear Pipeline",
            "version": 1,
        },
        "default_llm_profile": "openai_gpt4",
        "llm_profiles": {
            "openai_gpt4": {
                "provider": "openai",
                "model": "gpt-4o",
                "credentials_ref": "key_1",
            }
        },
        "agents": [
            {
                "id": "agent_worker",
                "profile": "assistant",
            }
        ],
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "task",
                "type": "agent",
                "agent_id": "agent_worker",
                "output_schema": {"$ref": "schemas/output.json"},
                "config": {"timeout_seconds": agent_timeout},
                "retry": {"max_attempts": 3, "delay_seconds": 1.0},
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {
                "from": "inp",
                "to": "task",
                "input_mapping": [{"to": "query", "from": "run.input.text"}],
            },
            {"from": "task", "to": "out"},
        ],
    })


@pytest.mark.asyncio
async def test_successful_linear_run(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter([{"summary": "All tasks done"}])
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=resolver,
        )

        spec = make_pipeline()
        run = await engine.start_run(spec, {"text": "hello world"})

        assert run.status == RunStatus.succeeded
        out = await engine.get_run_output(run.run_id)
        assert out == {"summary": "All tasks done"}

        # Verify event folding projection
        all_events = await storage.read(lambda c: event_repo.events_after(c, run.run_id))
        all_nodes = await storage.read(lambda c: node_repo.list_nodes(c, run.run_id))

        for node_exec in all_nodes:
            node_evs = [e for e in all_events if e.node_id == node_exec.key.node_id]
            replayed = fold_node_events(node_evs)
            assert replayed.status == node_exec.status
            assert replayed.attempt == node_exec.attempt


@pytest.mark.asyncio
async def test_retry_on_rate_limit_with_sleeper(tmp_path: Path) -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)

    async with open_storage(tmp_path, clock) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter([
            LLMError(ErrorCode.llm_rate_limit, "Rate limited on attempt 1"),
            {"summary": "Succeeded on attempt 2"},
        ])
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=resolver,
            clock=clock,
            sleeper=sleeper,
        )

        spec = make_pipeline()
        run = await engine.start_run(spec, {"text": "hello"})

        assert run.status == RunStatus.succeeded
        assert len(sleeper.sleep_calls) >= 1  # Slept via FakeSleeper without delay
        task_node = await storage.read(
            lambda c: node_repo.get_node(c, node_repo.NodeKey.of(run.run_id, "task", 1))
        )
        assert task_node is not None
        assert task_node.attempt == 2
        assert task_node.status == NodeStatus.succeeded


@pytest.mark.asyncio
async def test_retry_exhaustion_fail_fast(tmp_path: Path) -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)

    async with open_storage(tmp_path, clock) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter([
            LLMError(ErrorCode.llm_rate_limit, "Attempt 1 failed"),
            LLMError(ErrorCode.llm_rate_limit, "Attempt 2 failed"),
            LLMError(ErrorCode.llm_rate_limit, "Attempt 3 failed"),
        ])
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=resolver,
            clock=clock,
            sleeper=sleeper,
        )

        spec = make_pipeline()
        run = await engine.start_run(spec, {"text": "hello"})

        assert run.status == RunStatus.failed
        assert run.error is not None
        assert run.error.code == ErrorCode.llm_rate_limit

        out_node = await storage.read(
            lambda c: node_repo.get_node(c, node_repo.NodeKey.of(run.run_id, "out", 1))
        )
        assert out_node is not None
        assert out_node.status == NodeStatus.cancelled


@pytest.mark.asyncio
async def test_output_schema_violation_no_retry(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter([{"wrong_key": 123}])
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=resolver,
        )

        spec = make_pipeline()
        run = await engine.start_run(spec, {"text": "hello"})

        assert run.status == RunStatus.failed
        assert run.error is not None
        assert run.error.code == ErrorCode.output_schema_violation


@pytest.mark.asyncio
async def test_node_timeout(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=resolver,
            config=EngineConfig(default_timeout_seconds=0.05),
        )

        spec = make_pipeline(agent_timeout=0.05)

        run = await engine.start_run(spec, {"text": "timeout test"})
        assert run.status == RunStatus.failed
        assert run.error is not None
        assert run.error.code == ErrorCode.node_timeout


@pytest.mark.asyncio
async def test_cancellation_mid_call(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True
        engine = Engine(
            storage,
            llm_adapter=fake_llm,
            schema_resolver=resolver,
        )

        spec = make_pipeline()
        run = await engine.start_run(spec, {"text": "cancel test"}, wait=False)

        await asyncio.sleep(0.05)
        await engine.cancel_run(run.run_id)
        final_run = await engine.wait_for_run(run.run_id)

        assert final_run.status == RunStatus.cancelled


@pytest.mark.asyncio
async def test_determinism_identical_runs(tmp_path: Path) -> None:
    dir1 = tmp_path / "db1"
    dir2 = tmp_path / "db2"

    async def _execute_and_get_events(db_dir: Path) -> list[tuple]:
        async with open_storage(db_dir, SystemClock()) as storage:
            resolver = DictSchemaResolver(SCHEMAS)
            fake_llm = FakeLLMAdapter([{"summary": "deterministic"}])
            engine = Engine(storage, llm_adapter=fake_llm, schema_resolver=resolver)
            spec = make_pipeline()
            run = await engine.start_run(spec, {"text": "same input"})
            raw_evs = await storage.read(lambda c: event_repo.events_after(c, run.run_id))
            return [(e.type, e.node_id, e.iteration, e.attempt, e.error_code, e.data) for e in raw_evs]

    events1 = await _execute_and_get_events(dir1)
    events2 = await _execute_and_get_events(dir2)

    assert events1 == events2