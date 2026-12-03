import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import RunId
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
from agent_runtime.engine.engine import Engine, RunAlreadyActive
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.engine.retry import calculate_retry
from agent_runtime.llm.contracts import LLMError
from agent_runtime.recovery.reevaluate import reevaluate_run
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import nodes as node_repo
from agent_runtime.storage.repositories import runs as run_repo
from tests.support.fake_llm import DictSchemaResolver, FakeClock, FakeLLMAdapter


def test_structured_error_message_truncation() -> None:
    long_msg = "X" * 1000
    err = StructuredError.create(code=ErrorCode.internal_error, message=long_msg)
    assert len(err.message) == 500
    assert err.message.endswith("... [truncated]")


def test_calculate_retry_with_retry_after_and_overflow_protection() -> None:
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    policy = RetryPolicy(
        max_attempts=10,
        delay_seconds=2.0,
        backoff_multiplier=5.0,
        max_delay_seconds=30.0,
    )
    err = StructuredError.create(code=ErrorCode.llm_rate_limit, message="rate limit")

    decision = calculate_retry(policy, attempt=1, error=err, now=now, retry_after=45.0)
    assert decision.should_retry is True
    assert decision.delay_seconds == 45.0

    decision_large = calculate_retry(policy, attempt=8, error=err, now=now)
    assert decision_large.should_retry is True
    assert decision_large.delay_seconds == 30.0


def test_schema_validation_offline_no_network() -> None:
    schemas = {
        "schemas/test.json": {
            "type": "object",
            "properties": {"val": {"type": "integer"}},
            "required": ["val"],
        }
    }
    resolver = DictSchemaResolver(schemas)
    ref = SchemaRef.model_validate({"$ref": "schemas/test.json"})
    validate_against_schema({"val": 42}, ref, resolver, "test_node")


@pytest.mark.asyncio
async def test_reevaluate_run_pending_and_all_terminal(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        run_id_a = RunId("run_a")
        await storage.write(
            lambda tx: run_repo.insert_run(
                tx.conn,
                Run.model_validate({
                    "run_id": run_id_a,
                    "pipeline_id": "p1",
                    "spec_hash": "a" * 64,
                    "status": RunStatus.recovering,
                    "created_at": tx.now,
                }),
                spec_json='{"schema_version":1}',
            )
        )
        await storage.write(
            lambda tx: node_repo.insert_node_execution(
                tx.conn,
                NodeExecution.model_validate({
                    "key": NodeKey.of(run_id_a, "node_pending", 1),
                    "status": NodeStatus.pending,
                    "attempt": 1,
                }),
            )
        )
        res_a = await reevaluate_run(storage, run_id_a)
        assert res_a == RunStatus.running

        run_id_b = RunId("run_b")
        await storage.write(
            lambda tx: run_repo.insert_run(
                tx.conn,
                Run.model_validate({
                    "run_id": run_id_b,
                    "pipeline_id": "p1",
                    "spec_hash": "b" * 64,
                    "status": RunStatus.recovering,
                    "created_at": tx.now,
                }),
                spec_json='{"schema_version":1}',
            )
        )
        await storage.write(
            lambda tx: node_repo.insert_node_execution(
                tx.conn,
                NodeExecution.model_validate({
                    "key": NodeKey.of(run_id_b, "node_done", 1),
                    "status": NodeStatus.succeeded,
                    "attempt": 1,
                    "output": {"ok": True},
                    "finished_at": tx.now,
                }),
            )
        )
        res_b = await reevaluate_run(storage, run_id_b)
        assert res_b == RunStatus.running


@pytest.mark.asyncio
async def test_nan_infinity_rejected_as_llm_invalid_output(tmp_path: Path) -> None:
    from tests.engine.test_engine_integration import SCHEMAS, make_pipeline

    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter([{"summary": float("nan")}] * 3)
        engine = Engine(storage, llm_adapter=fake_llm, schema_resolver=resolver)
        spec = make_pipeline()

        run = await engine.start_run(spec, {"text": "test"})
        assert run.status == RunStatus.failed
        assert run.error is not None
        assert run.error.code == ErrorCode.llm_invalid_output


@pytest.mark.asyncio
async def test_run_already_active_protection(tmp_path: Path) -> None:
    from tests.engine.test_engine_integration import SCHEMAS, make_pipeline

    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True
        engine = Engine(storage, llm_adapter=fake_llm, schema_resolver=resolver)
        spec = make_pipeline()

        run = await engine.start_run(spec, {"text": "active"}, wait=False)

        with pytest.raises(RunAlreadyActive):
            await engine.resume_run(run.run_id, wait=False)

        await engine.cancel_run(run.run_id)
        await engine.wait_for_run(run.run_id)


@pytest.mark.asyncio
async def test_cancel_run_without_active_runner(tmp_path: Path) -> None:
    from tests.engine.test_engine_integration import SCHEMAS, make_pipeline

    async with open_storage(tmp_path, SystemClock()) as storage:
        resolver = DictSchemaResolver(SCHEMAS)
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True
        engine1 = Engine(storage, llm_adapter=fake_llm, schema_resolver=resolver)
        spec = make_pipeline()

        run = await engine1.start_run(spec, {"text": "cancel-cold"}, wait=False)

        await asyncio.sleep(0.05)

        engine2 = Engine(storage, llm_adapter=fake_llm, schema_resolver=resolver)
        await engine2.cancel_run(run.run_id)

        await engine1.shutdown()

        db_run = await storage.read(lambda c: run_repo.get_run(c, run.run_id))
        assert db_run is not None
        assert db_run.status == RunStatus.cancelled

        all_nodes = await storage.read(lambda c: node_repo.list_nodes(c, run.run_id))
        for n in all_nodes:
            assert n.status in (NodeStatus.cancelled, NodeStatus.succeeded)