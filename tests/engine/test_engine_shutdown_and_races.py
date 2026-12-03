import asyncio
from pathlib import Path

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import RunId
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.engine.engine import (
    Engine,
    EngineError,
    RunAlreadyActive,
    SchemaResolverRequiredError,
)
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import nodes as node_repo
from agent_runtime.storage.repositories import runs as run_repo
from tests.support.fake_llm import DictSchemaResolver, FakeLLMAdapter
from tests.engine.test_engine_integration import SCHEMAS, make_pipeline


@pytest.mark.asyncio
async def test_shutdown_leaves_run_in_running_for_recovery(tmp_path: Path) -> None:
    """Shutdown must NOT cancel runs: it leaves them in running so restart recovers them."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True
        engine = Engine(storage, llm_adapter=fake_llm, schema_resolver=DictSchemaResolver(SCHEMAS))
        spec = make_pipeline()

        run = await engine.start_run(spec, {"text": "shutdown-test"}, wait=False)
        await asyncio.sleep(0.05)

        await engine.shutdown(drain_timeout=0.0, force_timeout=0.2)

        db_run = await storage.read(lambda c: run_repo.get_run(c, run.run_id))
        assert db_run is not None
        assert db_run.status == RunStatus.running, "Shutdown must NOT mark run as cancelled!"


@pytest.mark.asyncio
async def test_shutdown_drain_allows_finishing_active_nodes(tmp_path: Path) -> None:
    """With drain_timeout > 0, in-flight node tasks complete and are committed cleanly."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        llm_started = asyncio.Event()

        class DelayLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                llm_started.set()
                await asyncio.sleep(0.1)
                return LLMResponse(
                    content='{"summary": "Drained successfully"}',
                    model="test-model",
                )

        engine = Engine(
            storage,
            llm_adapter=DelayLLM(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )
        spec = make_pipeline()

        run = await engine.start_run(spec, {"text": "drain-test"}, wait=False)

        await asyncio.wait_for(llm_started.wait(), timeout=3.0)

        await engine.shutdown(drain_timeout=1.0)

        db_node = await storage.read(
            lambda c: node_repo.get_node(c, NodeKey.of(run.run_id, "task", 1))
        )
        assert db_node is not None
        assert db_node.status == NodeStatus.succeeded


@pytest.mark.asyncio
async def test_resume_run_concurrent_race_protection(tmp_path: Path) -> None:
    """Simultaneous concurrent calls to resume_run cannot duplicate runner."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True
        engine1 = Engine(storage, llm_adapter=fake_llm, schema_resolver=DictSchemaResolver(SCHEMAS))
        spec = make_pipeline()

        run = await engine1.start_run(spec, {"text": "race"}, wait=False)
        await engine1.shutdown(drain_timeout=0.0)

        engine2 = Engine(storage, llm_adapter=fake_llm, schema_resolver=DictSchemaResolver(SCHEMAS))

        results = await asyncio.gather(
            engine2.resume_run(run.run_id, wait=False),
            engine2.resume_run(run.run_id, wait=False),
            return_exceptions=True,
        )

        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, Exception)]

        assert len(successes) == 1
        assert len(failures) == 1
        assert isinstance(failures[0], RunAlreadyActive)

        await engine2.shutdown()

@pytest.mark.asyncio
async def test_engine_rejects_new_runs_after_shutdown(tmp_path: Path) -> None:
    """After shutdown(), Engine rejects start_run and resume_run."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        engine = Engine(storage, llm_adapter=FakeLLMAdapter(), schema_resolver=DictSchemaResolver(SCHEMAS))
        await engine.shutdown()

        spec = make_pipeline()
        with pytest.raises(EngineError, match="Engine is shutting down"):
            await engine.start_run(spec, {"text": "fail"})

        with pytest.raises(EngineError, match="Engine is shutting down"):
            await engine.resume_run(RunId("run_any"))
            
@pytest.mark.asyncio
async def test_schema_resolver_is_strictly_required_if_schemas_present(tmp_path: Path) -> None:
    """Pipelines with output_schema must be rejected if engine has no schema_resolver."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        engine = Engine(storage, llm_adapter=FakeLLMAdapter(), schema_resolver=None)
        spec = make_pipeline()

        with pytest.raises(SchemaResolverRequiredError, match="no 'schema_resolver' was provided"):
            await engine.start_run(spec, {"text": "fail"})