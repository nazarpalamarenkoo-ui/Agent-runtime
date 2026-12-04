from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from agent_runtime.common.ids import CallId, RunId
from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.errors import ErrorCode, create_structured_error
from agent_runtime.contracts.events import Actor
from agent_runtime.contracts.pipeline import (
    PipelineSpec,
    canonical_json,
    compute_spec_hash,
)
from agent_runtime.contracts.runtime import NodeKey, Run
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
)
from agent_runtime.contracts.tool_calls import (
    ToolCallRecord,
    ToolCallStatus,
    ToolEffect,
)
from agent_runtime.recovery.reconcile import reconcile_on_startup
from agent_runtime.recovery.scan import scan_for_recovery
from agent_runtime.storage.database import Storage, open_storage
from agent_runtime.storage.repositories import nodes, runs, tool_calls
from agent_runtime.storage.transitions import (
    apply_node_transition,
    apply_run_transition,
    create_run,
)
from agent_runtime.contracts.events import NodeTransitionData
from agent_runtime.state_machine.replay import fold_node_events, fold_tool_events
from agent_runtime.storage.repositories import events

class MutableTestClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> None:
        self._now += delta


def _spec() -> PipelineSpec:
    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "pipe_rec", "name": "Recovery Pipeline", "version": 1},
        "nodes": [
            {"id": "n1", "type": "input"},
            {"id": "n2", "type": "output"},
        ],
    })


@pytest.fixture
async def storage(tmp_path: Path):
    clock = MutableTestClock()
    async with open_storage(tmp_path / "rec_home", clock, num_readers=2) as st:
        yield st


@pytest.mark.asyncio
async def test_reconcile_node_running_no_intent_recovers_to_ready_and_resumes_run(storage: Storage) -> None:
    """Running node with NO open intent recovers to ready (attempt + 1), and run resumes to running."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_clean"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "n1", 1)

    # Move run to running, node to running
    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    report = await reconcile_on_startup(storage)

    # Node transitioned: crash_no_intent -> recovering -> ready
    assert key in report.nodes_recovered_to_ready
    db_node = await storage.read(lambda conn: nodes.get_node(conn, key))
    assert db_node is not None
    assert db_node.status == NodeStatus.ready
    assert db_node.attempt == 2  # attempt incremented on recovery_resolved!

    # Run transitioned: crash_detected -> recovering -> recovery_resolved -> running
    assert run.run_id in report.runs_resumed_running
    db_run = await storage.read(lambda conn: runs.get_run(conn, run.run_id))
    assert db_run is not None
    assert db_run.status == RunStatus.running


@pytest.mark.asyncio
async def test_reconcile_node_running_with_open_intent_becomes_indeterminate(storage: Storage) -> None:
    """Running node with an open intent transitions to indeterminate; run remains in recovering."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_intent"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "n1", 1)

    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    # Open unclosed write intent
    call_rec = ToolCallRecord(
        call_id=CallId("call_rec_1"),
        run_id=run.run_id,
        node_id=key.node_id,
        iteration=key.iteration,
        attempt=1,
        tool="db_tool",
        operation="insert",
        effect=ToolEffect.write,
        status=ToolCallStatus.intent,
        intent_at=storage.clock.now(),
    )
    await tool_calls.record_tool_intent(storage.writer, call_rec)

    report = await reconcile_on_startup(storage)

    # Node must become indeterminate
    assert key in report.nodes_marked_indeterminate
    db_node = await storage.read(lambda conn: nodes.get_node(conn, key))
    assert db_node is not None
    assert db_node.status == NodeStatus.indeterminate

    # Run transitions recovering -> waiting_for_approval (no nodes can advance, indeterminate blocks)
    assert run.run_id in report.runs_to_recovering
    assert run.run_id not in report.runs_resumed_running
    db_run = await storage.read(lambda conn: runs.get_run(conn, run.run_id))
    assert db_run is not None
    assert db_run.status == RunStatus.waiting_for_approval


@pytest.mark.asyncio
async def test_reconcile_node_with_completed_write_mutation_becomes_indeterminate(storage: Storage) -> None:
    """Design decision: node with completed write mutation in this attempt MUST become indeterminate to avoid duplicates."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_mut"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "n1", 1)

    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    # Perform and complete write mutation
    call_rec = ToolCallRecord(
        call_id=CallId("call_done_1"),
        run_id=run.run_id,
        node_id=key.node_id,
        iteration=key.iteration,
        attempt=1,
        tool="charge_api",
        operation="charge",
        effect=ToolEffect.destructive,
        status=ToolCallStatus.intent,
        intent_at=storage.clock.now(),
    )
    await tool_calls.record_tool_intent(storage.writer, call_rec)
    await tool_calls.record_tool_result(storage.writer, call_rec.call_id)

    # Verify no open intents remain, but mutation is completed
    scan = await scan_for_recovery(storage)
    assert len(scan.running_nodes) == 1
    assert scan.running_nodes[0].has_open_intent is False
    assert scan.running_nodes[0].has_completed_mutations is True

    # Reconcile on startup
    report = await reconcile_on_startup(storage)

    # Node MUST be marked indeterminate to protect against silent duplicate charges
    assert key in report.nodes_marked_indeterminate
    db_node = await storage.read(lambda conn: nodes.get_node(conn, key))
    assert db_node is not None
    assert db_node.status == NodeStatus.indeterminate


@pytest.mark.asyncio
async def test_reconcile_node_with_completed_read_call_safely_recovers_to_ready(storage: Storage) -> None:
    """Read-only calls have no mutations; node safely recovers to ready (attempt + 1)."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_read"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "n1", 1)

    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    # Complete read-only tool call
    read_call = ToolCallRecord(
        call_id=CallId("call_read_1"),
        run_id=run.run_id,
        node_id=key.node_id,
        iteration=key.iteration,
        attempt=1,
        tool="search_api",
        operation="query",
        effect=ToolEffect.read,
        status=ToolCallStatus.succeeded,
        intent_at=None,
        finished_at=storage.clock.now(),
    )
    await storage.write(lambda tx: tool_calls.insert_tool_call(tx.conn, read_call))

    report = await reconcile_on_startup(storage)

    # Read-only calls do NOT trigger indeterminate; node recovers cleanly to ready
    assert key in report.nodes_recovered_to_ready
    db_node = await storage.read(lambda conn: nodes.get_node(conn, key))
    assert db_node is not None
    assert db_node.status == NodeStatus.ready
    assert db_node.attempt == 2


@pytest.mark.asyncio
async def test_reconcile_unaltered_statuses(storage: Storage) -> None:
    """Nodes in retry_wait, waiting_for_approval, ready, pending remain untouched."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_unaltered"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    k1 = NodeKey.of(run.run_id, "n1", 1)
    k2 = NodeKey.of(run.run_id, "n2", 1)

    # n1 moves: pending -> ready -> running -> retry_wait
    retry_time = storage.clock.now() + timedelta(minutes=5)
    err = create_structured_error(ErrorCode.llm_rate_limit, "Rate limited")
    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, k1, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, k1, NodeTrigger.started, Actor.engine)
    await apply_node_transition(storage, k1, NodeTrigger.retryable_error, Actor.engine, error=err, retry_at=retry_time)

    # n2 is still pending

    report = await reconcile_on_startup(storage)

    assert k1 not in report.nodes_recovered_to_ready
    assert k1 not in report.nodes_marked_indeterminate

    node_1 = await storage.read(lambda conn: nodes.get_node(conn, k1))
    assert node_1 is not None
    assert node_1.status == NodeStatus.retry_wait
    assert node_1.retry_at == retry_time

    node_2 = await storage.read(lambda conn: nodes.get_node(conn, k2))
    assert node_2 is not None
    assert node_2.status == NodeStatus.pending


@pytest.mark.asyncio
async def test_reconcile_idempotency(storage: Storage) -> None:
    """Running reconcile twice in succession produces no changes to nodes on the second run."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_idem"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "n1", 1)

    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    # First reconciliation
    rep1 = await reconcile_on_startup(storage)
    assert len(rep1.nodes_recovered_to_ready) == 1

    # Second reconciliation: node is already ready, so no nodes need recovery
    rep2 = await reconcile_on_startup(storage)
    assert len(rep2.nodes_recovered_to_ready) == 0
    assert len(rep2.nodes_marked_indeterminate) == 0

    # Node remains in ready, attempt counter did not increase again
    db_node = await storage.read(lambda conn: nodes.get_node(conn, key))
    assert db_node is not None
    assert db_node.status == NodeStatus.ready
    assert db_node.attempt == 2
    
@pytest.mark.asyncio
async def test_reconcile_is_strictly_idempotent(storage: Storage) -> None:
    """Property 1: A repeated run of reconcile_on_startup produces zero state changes and zero new events."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_strict_idem"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "n1", 1)

    # Start run and node
    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    # 1. First reconciliation recovers node to ready and run to running
    rep1 = await reconcile_on_startup(storage)
    assert len(rep1.nodes_recovered_to_ready) == 1
    assert len(rep1.runs_resumed_running) == 1

    events_after_first = await storage.read(lambda conn: events.events_after(conn, run.run_id, after_seq=0, limit=500))
    count_after_first = len(events_after_first)

    # 2. Second reconciliation must be a complete no-op!
    rep2 = await reconcile_on_startup(storage)
    assert rep2.runs_to_recovering == ()
    assert rep2.runs_resumed_running == ()
    assert rep2.nodes_recovered_to_ready == ()
    assert rep2.nodes_marked_indeterminate == ()

    # Zero new events emitted in the database!
    events_after_second = await storage.read(lambda conn: events.events_after(conn, run.run_id, after_seq=0, limit=500))
    assert len(events_after_second) == count_after_first


@pytest.mark.asyncio
async def test_reconcile_survives_own_crash_midway(storage: Storage, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "pipe_3", "name": "3 Node Pipe", "version": 1},
        "nodes": [
            {"id": "n1", "type": "input"},
            {"id": "n2", "type": "output"},
            {"id": "n3", "type": "output"},
        ],
    })
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_mid_crash"), pipeline_id="pipe_3", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)

    k1 = NodeKey.of(run.run_id, "n1", 1)
    k2 = NodeKey.of(run.run_id, "n2", 1)
    k3 = NodeKey.of(run.run_id, "n3", 1)

    # All 3 nodes are running
    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)
    for k in (k1, k2, k3):
        await apply_node_transition(storage, k, NodeTrigger.dependencies_satisfied, Actor.engine)
        await apply_node_transition(storage, k, NodeTrigger.started, Actor.engine)

    # Simulate crash during reconciliation after recovering exactly 1 node (k1)
    original_apply_node = apply_node_transition
    recovered_count = 0

    async def _failing_apply_node(*args, **kwargs):
        nonlocal recovered_count
        res = await original_apply_node(*args, **kwargs)
        # Check trigger whether passed as keyword or positional argument
        trigger = kwargs.get("trigger") or (args[2] if len(args) > 2 else None)
        if trigger == NodeTrigger.recovery_resolved:
            recovered_count += 1
            if recovered_count == 1:
                # Abruptly crash after k1 is recovered to ready
                raise RuntimeError("Simulated crash in the middle of reconciliation!")
        return res

    monkeypatch.setattr("agent_runtime.recovery.reconcile.apply_node_transition", _failing_apply_node)

    with pytest.raises(RuntimeError, match="Simulated crash"):
        await reconcile_on_startup(storage)

    # At this point:
    # k1 is ready (attempt 2), k2 and k3 are still running, run is in recovering
    node_1 = await storage.read(lambda conn: nodes.get_node(conn, k1))
    assert node_1 is not None and node_1.status == NodeStatus.ready and node_1.attempt == 2

    # Remove the failure hook: next startup resumes reconciliation
    monkeypatch.undo()

    rep_resume = await reconcile_on_startup(storage)

    # k2 and k3 cleanly recover, k1 is not touched again (attempt stays 2)
    assert set(rep_resume.nodes_recovered_to_ready) == {k2, k3}
    assert run.run_id in rep_resume.runs_resumed_running

    all_nodes = await storage.read(lambda conn: nodes.list_nodes(conn, run.run_id))
    for n in all_nodes:
        assert n.status == NodeStatus.ready
        assert n.attempt == 2  # No node incremented twice!


@pytest.mark.asyncio
async def test_reconcile_projection_equals_fold_consistency(storage: Storage) -> None:
    """Property 3: After reconciliation completes, the event log fold exactly matches the DB projections."""
    spec = _spec()
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_fold_rec"), pipeline_id="pipe_rec", spec_hash=spec_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    k1 = NodeKey.of(run.run_id, "n1", 1)
    k2 = NodeKey.of(run.run_id, "n2", 1)

    await apply_run_transition(storage, run.run_id, RunTrigger.started, Actor.engine)

    # k1: running with NO intent -> should become ready
    await apply_node_transition(storage, k1, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, k1, NodeTrigger.started, Actor.engine)

    # k2: running WITH open intent -> should become indeterminate
    await apply_node_transition(storage, k2, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, k2, NodeTrigger.started, Actor.engine)
    call_rec = ToolCallRecord(
        call_id=CallId("call_fold_1"),
        run_id=run.run_id,
        node_id=k2.node_id,
        iteration=k2.iteration,
        attempt=1,
        tool="db_tool",
        operation="write",
        effect=ToolEffect.write,
        status=ToolCallStatus.intent,
        intent_at=storage.clock.now(),
    )
    await tool_calls.record_tool_intent(storage.writer, call_rec)

    # Reconcile on startup
    await reconcile_on_startup(storage)

    # Fetch complete event log
    all_events = await storage.read(lambda conn: events.events_after(conn, run.run_id, after_seq=0, limit=500))

    # 1. Fold events for k1 and compare with database projection
    k1_events = [e for e in all_events if e.node_id == k1.node_id and isinstance(e.data, NodeTransitionData)]
    replayed_k1 = fold_node_events(k1_events)
    db_k1 = await storage.read(lambda conn: nodes.get_node(conn, k1))
    assert db_k1 is not None
    assert replayed_k1.status == db_k1.status == NodeStatus.ready
    assert replayed_k1.attempt == db_k1.attempt == 2

    # 2. Fold events for k2 and compare with database projection
    k2_events = [e for e in all_events if e.node_id == k2.node_id and isinstance(e.data, NodeTransitionData)]
    replayed_k2 = fold_node_events(k2_events)
    db_k2 = await storage.read(lambda conn: nodes.get_node(conn, k2))
    assert db_k2 is not None
    assert replayed_k2.status == db_k2.status == NodeStatus.indeterminate

    # 3. Fold tool events and compare with tool_calls projection
    folded_tools = fold_tool_events(all_events)
    db_tool = await storage.read(lambda conn: tool_calls.get_tool_call(conn, CallId("call_fold_1")))
    assert db_tool is not None
    assert folded_tools[db_tool.call_id] == db_tool.status == ToolCallStatus.intent