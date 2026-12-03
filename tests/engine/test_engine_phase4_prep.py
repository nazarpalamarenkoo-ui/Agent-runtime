import asyncio
import json
from pathlib import Path
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import CallId, RunId
from agent_runtime.contracts.agent import AgentInstanceSpec, LLMProfile
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.nodes import AgentNode, InputNode, OutputNode, SchemaRef
from agent_runtime.contracts.pipeline import PipelineMeta, PipelineSpec, canonical_json, compute_spec_hash
from agent_runtime.contracts.runtime import NodeKey, Run
from agent_runtime.contracts.states import NodeStatus, NodeTrigger, RunStatus, RunTrigger
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolCallStatus, ToolEffect
from agent_runtime.engine.config import EngineConfig
from agent_runtime.engine.engine import Engine, MaxActiveRunsExceeded, StateConflictError
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import tool_calls
from agent_runtime.storage.transitions import apply_node_transition, apply_run_transition, create_run
from agent_runtime.validation.schema_resolver import FileSchemaResolver, extract_pipeline_schemas
from agent_runtime.contracts.events import Actor


def _make_spec() -> PipelineSpec:
    return PipelineSpec(
        schema_version=1,
        pipeline=PipelineMeta(id=SpecId("p_4_0"), name="Phase 4.0 Pipeline", version=1),
        default_llm_profile=SpecId("default"),
        llm_profiles={
            SpecId("default"): LLMProfile(
                provider=SpecId("mock"),
                model="mock-v1",
                credentials_ref=SpecId("mock_cred"),
            )
        },
        agents=(
            AgentInstanceSpec(id=SpecId("ag"), profile=SpecId("assistant")),
        ),
        nodes=(
            InputNode(id=SpecId("inp"), type="input"),
            AgentNode(
                id=SpecId("work"),
                type="agent",
                agent_id=SpecId("ag"),
                output_schema=SchemaRef(ref="schemas/out.json"),
            ),
            OutputNode(id=SpecId("out"), type="output"),
        ),
        edges=(
            EdgeSpec.model_validate({"from": "inp", "to": "work"}),
            EdgeSpec.model_validate({"from": "work", "to": "out"}),
        ),
    )


class FastMockLLM:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        return LLMResponse(model=request.model, content='{"result": "ok"}')


@pytest.mark.asyncio
async def test_restart_engine_without_schema_files_on_disk(tmp_path: Path):
    db_dir = tmp_path / "db"
    schema_dir = tmp_path / "schemas_root"
    (schema_dir / "schemas").mkdir(parents=True)
    schema_file = schema_dir / "schemas" / "out.json"
    schema_file.write_text(
        json.dumps({
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
            "additionalProperties": False,
        }),
        encoding="utf-8",
    )

    spec = _make_spec()
    file_resolver = FileSchemaResolver(schema_dir)
    schemas_snap = extract_pipeline_schemas(spec.nodes, file_resolver)

    clock = SystemClock()
    run_id = RunId("run_snap_schema_1")

    # 1. Create run and simulate mid-execution crash while schemas existed on disk
    async with open_storage(db_dir, clock) as storage:
        spec_str = canonical_json(spec)
        spec_hash = compute_spec_hash(spec_str)
        now = clock.now()
        run_obj = Run(
            run_id=run_id,
            pipeline_id=spec.pipeline.id,
            spec_hash=spec_hash,
            status=RunStatus.created,
            input={"x": 1},
            created_at=now,
        )
        await create_run(storage, run_obj, spec, now=now, schemas_snapshot=schemas_snap)
        await apply_run_transition(storage, run_id, RunTrigger.started, Actor.engine, now=now)
        await apply_node_transition(storage, NodeKey.of(run_id, SpecId("inp"), 1), NodeTrigger.dependencies_satisfied, Actor.engine, now=now)
        await apply_node_transition(storage, NodeKey.of(run_id, SpecId("inp"), 1), NodeTrigger.started, Actor.engine, now=now)
        await apply_node_transition(storage, NodeKey.of(run_id, SpecId("inp"), 1), NodeTrigger.succeeded, Actor.engine, now=now, output={"x": 1})
        await apply_node_transition(storage, NodeKey.of(run_id, SpecId("work"), 1), NodeTrigger.dependencies_satisfied, Actor.engine, now=now)
        await apply_node_transition(storage, NodeKey.of(run_id, SpecId("work"), 1), NodeTrigger.started, Actor.engine, now=now)

    # 2. Delete schema files from disk completely
    schema_file.unlink()
    assert not schema_file.exists()

    # 3. New Engine starts without on-disk schema_resolver and recovers via startup()
    async with open_storage(db_dir, clock) as storage:
        engine = Engine(
            storage,
            llm_adapter=FastMockLLM(),
            schema_resolver=None,  # Schema files no longer exist on disk
        )
        report = await engine.startup()
        assert run_id in report.runs_resumed_running

        final_run = await engine.wait_for_run(run_id)
        assert final_run.status == RunStatus.succeeded
        out = await engine.get_run_output(run_id)
        assert out == {"result": "ok"}

@pytest.mark.asyncio
async def test_credential_semaphore_limits_concurrent_llm_calls_across_runs(tmp_path: Path):
    db_dir = tmp_path / "db_sem"
    schema_dir = tmp_path / "schemas_sem"
    (schema_dir / "schemas").mkdir(parents=True)
    (schema_dir / "schemas" / "out.json").write_text(
        json.dumps({"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"]}),
        encoding="utf-8",
    )

    class ConcurrencyTrackingLLM:
        def __init__(self) -> None:
            self.active = 0
            self.max_observed = 0

        async def generate(self, request: LLMRequest) -> LLMResponse:
            self.active += 1
            if self.active > self.max_observed:
                self.max_observed = self.active
            try:
                await asyncio.sleep(0.15)
                return LLMResponse(model=request.model, content='{"result": "ok"}')
            finally:
                self.active -= 1

    tracker = ConcurrencyTrackingLLM()
    spec = _make_spec()
    resolver = FileSchemaResolver(schema_dir)

    async with open_storage(db_dir, SystemClock()) as storage:
        engine = Engine(
            storage,
            llm_adapter=tracker,
            schema_resolver=resolver,
            config=EngineConfig(
                max_active_runs=3,
                max_concurrent_llm_calls_per_credential=1,
            ),
        )

        r1, r2 = await asyncio.gather(
            engine.start_run(spec, {"i": 1}, wait=True),
            engine.start_run(spec, {"i": 2}, wait=True),
        )
        assert r1.status == RunStatus.succeeded
        assert r2.status == RunStatus.succeeded
        assert tracker.max_observed == 1, (
            f"Expected max 1 concurrent LLM call on shared credentials_ref, got {tracker.max_observed}"
        )
@pytest.mark.asyncio
async def test_resolve_node_and_concurrent_conflict_409(tmp_path: Path):
    db_dir = tmp_path / "db"
    schema_dir = tmp_path / "schemas_root"
    (schema_dir / "schemas").mkdir(parents=True)
    (schema_dir / "schemas" / "out.json").write_text(
        json.dumps({"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"]}),
        encoding="utf-8",
    )

    spec = _make_spec()
    resolver = FileSchemaResolver(schema_dir)
    schemas_snap = extract_pipeline_schemas(spec.nodes, resolver)
    clock = SystemClock()
    run_id = RunId("run_indet_1")

    async with open_storage(db_dir, clock) as storage:
        spec_str = canonical_json(spec)
        spec_hash = compute_spec_hash(spec_str)
        now = clock.now()
        run_obj = Run(
            run_id=run_id,
            pipeline_id=spec.pipeline.id,
            spec_hash=spec_hash,
            status=RunStatus.created,
            input={},
            created_at=now,
        )
        await create_run(storage, run_obj, spec, now=now, schemas_snapshot=schemas_snap)
        await apply_run_transition(storage, run_id, RunTrigger.started, Actor.engine, now=now)

        inp_key = NodeKey.of(run_id, SpecId("inp"), 1)
        await apply_node_transition(storage, inp_key, NodeTrigger.dependencies_satisfied, Actor.engine, now=now)
        await apply_node_transition(storage, inp_key, NodeTrigger.started, Actor.engine, now=now)
        await apply_node_transition(storage, inp_key, NodeTrigger.succeeded, Actor.engine, now=now, output={})

        work_key = NodeKey.of(run_id, SpecId("work"), 1)
        await apply_node_transition(storage, work_key, NodeTrigger.dependencies_satisfied, Actor.engine, now=now)
        await apply_node_transition(storage, work_key, NodeTrigger.started, Actor.engine, now=now)

        # Record open tool.intent (mutation) and simulate crash
        await tool_calls.record_tool_intent(
            storage.writer,
            ToolCallRecord(
                call_id=CallId("call_mut_1"),
                run_id=run_id,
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

        engine = Engine(storage, llm_adapter=FastMockLLM(), schema_resolver=resolver)
        rep = await engine.startup()
        assert work_key in rep.nodes_marked_indeterminate

        detail = await engine.get_run_detail(run_id)
        assert detail.run.status == RunStatus.waiting_for_approval

        # Concurrent resolve_node race between two clients
        results = await asyncio.gather(
            engine.resolve_node(run_id, SpecId("work"), "retry", comment="Client A retry"),
            engine.resolve_node(run_id, SpecId("work"), "skip", comment="Client B skip"),
            return_exceptions=True,
        )

        successes = [r for r in results if not isinstance(r, BaseException)]
        conflicts = [r for r in results if isinstance(r, StateConflictError)]
        assert len(successes) == 1
        assert len(conflicts) == 1
        assert conflicts[0].current_status is not None

        final_run = await engine.wait_for_run(run_id)
        assert final_run.status == RunStatus.succeeded


@pytest.mark.asyncio
async def test_max_active_runs_and_global_events(tmp_path: Path):
    db_dir = tmp_path / "db"
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws3 = tmp_path / "ws3"
    for w in (ws1, ws2, ws3):
        w.mkdir()

    schema_dir = tmp_path / "schemas_root"
    (schema_dir / "schemas").mkdir(parents=True)
    (schema_dir / "schemas" / "out.json").write_text(
        json.dumps({"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"]}),
        encoding="utf-8",
    )

    spec = _make_spec()
    resolver = FileSchemaResolver(schema_dir)

    async with open_storage(db_dir, SystemClock()) as storage:
        engine = Engine(
            storage,
            llm_adapter=FastMockLLM(delay=0.3),
            schema_resolver=resolver,
            config=EngineConfig(max_active_runs=2),
            storage_home=db_dir,
        )

        r1 = await engine.start_run(spec, {"i": 1}, workspace=ws1, wait=False)
        r2 = await engine.start_run(spec, {"i": 2}, workspace=ws2, wait=False)

        # 3rd concurrent run with limit 2 must immediately raise MaxActiveRunsExceeded
        with pytest.raises(MaxActiveRunsExceeded):
            await engine.start_run(spec, {"i": 3}, workspace=ws3, wait=False)

        done1 = await engine.wait_for_run(r1.run_id)
        done2 = await engine.wait_for_run(r2.run_id)
        assert done1.status == RunStatus.succeeded
        assert done2.status == RunStatus.succeeded
        assert done1.workspace == str(ws1.resolve())
        assert done2.workspace == str(ws2.resolve())

        all_runs = await engine.list_runs()
        assert len(all_runs) == 2

        global_events = await engine.events_after(None, after=0, limit=500)
        run_ids_in_events = {e.run_id for e in global_events}
        assert r1.run_id in run_ids_in_events
        assert r2.run_id in run_ids_in_events