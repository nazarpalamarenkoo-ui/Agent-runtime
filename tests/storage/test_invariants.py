import asyncio
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeVar, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_runtime.common.clock import Clock
from agent_runtime.common.ids import CallId, PayloadId, RunId
from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.errors import ErrorCode, create_structured_error
from agent_runtime.contracts.events import Actor, EventType
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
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
    is_terminal_node_status,
)
from agent_runtime.contracts.tool_calls import (
    ToolCallRecord,
    ToolCallStatus,
    ToolEffect,
)
from agent_runtime.state_machine.errors import (
    IntentOpen,
    InvalidTransition,
)
from agent_runtime.state_machine.planner import (
    RESOLVE_TRIGGERS,
    allowed_intent_triggers,
)
from agent_runtime.state_machine.replay import fold_node_events, fold_tool_events
from agent_runtime.storage.connection import connect_writer
from agent_runtime.storage.database import Storage, open_storage
from agent_runtime.storage.errors import (
    DatabaseCorrupted,
    DatabaseTooNew,
)
from agent_runtime.storage.migrations import get_migration_sql, migrate
from agent_runtime.storage.repositories import (
    edges,
    events,
    nodes,
    payloads,
    runs,
    tool_calls,
)
from agent_runtime.storage.retention import purge_expired_payloads
from agent_runtime.storage.transitions import (
    apply_node_transition,
    apply_run_transition,
    create_iteration_rows,
    create_run,
)
from agent_runtime.storage.writer import TransactionContext, WriterThread

T = TypeVar("T")


class MutableTestClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> None:
        self._now += delta

def _now() -> datetime:
    return datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)


def _spec_hash() -> str:
    return "0" * 64

def _spec(num_nodes: int = 2) -> PipelineSpec:
    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "pipe_inv", "name": "Invariant Pipeline", "version": 1},
        "nodes": [{"id": f"node_{i}", "type": "input" if i == 0 else "output"} for i in range(num_nodes)],
    })


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[Storage]:
    """Test fixture providing isolated Storage with dedicated reader pool."""
    clock = MutableTestClock()
    async with open_storage(tmp_path / "runtime_home", clock, num_readers=2) as st:
        yield st


async def read_db(storage: Storage, query_fn: Callable[[sqlite3.Connection], T]) -> T:
    """Helper ensuring all tests read exclusively via reader connections."""
    return await storage.read(query_fn)

@settings(max_examples=30, deadline=None)
@given(hypo_data=st.data())
def test_inv1_projection_equals_fold_hypothesis(hypo_data: st.DataObject) -> None:
    async def _run() -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            clock = MutableTestClock()
            async with open_storage(Path(tmp_dir), clock, num_readers=2) as storage:
                spec = _spec(1)
                spec_hash = compute_spec_hash(canonical_json(spec))
                run = Run(run_id=RunId("run_h"), pipeline_id="pipe_inv", spec_hash=spec_hash, status=RunStatus.running, created_at=clock.now())
                await create_run(storage, run, spec)
                key = NodeKey.of(run.run_id, "node_0", 1)

                steps = hypo_data.draw(st.integers(min_value=1, max_value=15))
                has_open_tool = False
                active_call_id: CallId | None = None

                for step in range(steps):
                    current_node = await read_db(storage, lambda conn: nodes.get_node(conn, key))
                    assert current_node is not None
                    if is_terminal_node_status(current_node.status):
                        break

                    node_attempt = current_node.attempt
                    has_mutations = await read_db(
                        storage,
                        lambda conn: tool_calls.has_completed_mutations(
                            conn, key, node_attempt
                        ),
                    )

                    allowed = list(
                        allowed_intent_triggers(
                            current_node.status, has_open_tool, has_mutations
                        )
                    )

                    allowed = list(
                        allowed_intent_triggers(
                            current_node.status, has_open_tool, has_mutations
                        )
                    )
                    if not allowed:
                        break

                    # Occasionally inject a tool intent when node is running
                    if current_node.status == NodeStatus.running and not has_open_tool and hypo_data.draw(st.booleans()):
                        active_call_id = CallId(f"call_{step}")
                        call_rec = ToolCallRecord(
                            call_id=active_call_id,
                            run_id=run.run_id,
                            node_id=key.node_id,
                            iteration=key.iteration,
                            attempt=current_node.attempt,
                            tool="io_tool",
                            operation="write",
                            effect=ToolEffect.write,
                            status=ToolCallStatus.intent,
                            intent_at=clock.now(),
                        )
                        await tool_calls.record_tool_intent(storage.writer, call_rec)
                        has_open_tool = True
                        continue

                    # Occasionally resolve tool call
                    if has_open_tool and active_call_id and hypo_data.draw(st.booleans()):
                        if hypo_data.draw(st.booleans()):
                            await tool_calls.record_tool_result(storage.writer, active_call_id)
                        else:
                            err = create_structured_error(ErrorCode.tool_failed, "Tool error")
                            await tool_calls.record_tool_failure(storage.writer, active_call_id, err)
                        has_open_tool = False
                        active_call_id = None
                        continue

                    trigger = hypo_data.draw(st.sampled_from(allowed))
                    err_arg = None
                    retry_at_arg = None
                    out_arg = None

                    if trigger == NodeTrigger.fatal_error:
                        err_arg = create_structured_error(ErrorCode.internal_error, "Fatal")
                    elif trigger == NodeTrigger.retryable_error:
                        err_arg = create_structured_error(ErrorCode.llm_rate_limit, "Rate limited")
                        retry_at_arg = clock.now() + timedelta(seconds=10)
                    elif trigger == NodeTrigger.succeeded:
                        out_arg = cast(JsonData, {"step": step})

                    clock.advance(timedelta(seconds=1))
                    await apply_node_transition(
                        storage,
                        key,
                        trigger,
                        Actor.engine,
                        error=err_arg,
                        retry_at=retry_at_arg,
                        output=out_arg,
                    )
                    # When exiting indeterminate via resolve_* or cancel_requested, the intent is abandoned
                    if trigger in RESOLVE_TRIGGERS or current_node.status == NodeStatus.indeterminate:
                        has_open_tool = False
                        active_call_id = None

                # Verify Node Event Folding Projection
                db_node = await read_db(storage, lambda conn: nodes.get_node(conn, key))
                assert db_node is not None
                evs = await read_db(storage, lambda conn: events.events_after(conn, run.run_id, after_seq=1, limit=500))
                replayed = fold_node_events(evs)
                assert replayed.status == db_node.status
                assert replayed.attempt == db_node.attempt

                # Invariant: No terminal node can have an open intent
                if is_terminal_node_status(db_node.status):
                    assert not has_open_tool, "Terminal node must NOT have an open intent!"
                    open_in_db = await read_db(
                        storage,
                        lambda conn: tool_calls.open_tool_calls_for_node(conn, key),
                    )
                    assert len(open_in_db) == 0, "Terminal node must have 0 open intents in DB!"

                # Verify Tool Event Folding Projection
                folded_tools = fold_tool_events(evs)
                stored_calls = await read_db(storage, lambda conn: conn.execute("SELECT call_id, status FROM tool_calls WHERE run_id = ?", (run.run_id,)).fetchall())
                for row in stored_calls:
                    cid, stat = CallId(row[0]), ToolCallStatus(row[1])
                    assert folded_tools[cid] == stat

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_inv2_intent_guard_blocks_succeeded_on_concurrent_intent(storage: Storage) -> None:
    """If an intent is recorded before succeeded transition runs, transition MUST be rejected with IntentOpen."""
    spec = _spec(1)
    spec_hash = compute_spec_hash(canonical_json(spec))

    run = Run(run_id=RunId("run_race"), pipeline_id="pipe_inv", spec_hash=spec_hash, status=RunStatus.running, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "node_0", 1)

    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)

    call_rec = ToolCallRecord(
        call_id=CallId("call_race_1"),
        run_id=run.run_id,
        node_id=key.node_id,
        iteration=key.iteration,
        attempt=1,
        tool="db_tool",
        operation="mutate",
        effect=ToolEffect.write,
        status=ToolCallStatus.intent,
        intent_at=storage.clock.now(),
    )
    await tool_calls.record_tool_intent(storage.writer, call_rec)

    with pytest.raises(IntentOpen):
        await apply_node_transition(
            storage,
            key,
            NodeTrigger.succeeded,
            Actor.engine,
            output=cast(JsonData, {"ok": True}),
        )

    node_db = await read_db(storage, lambda conn: nodes.get_node(conn, key))
    assert node_db is not None
    assert node_db.status == NodeStatus.running

@pytest.mark.asyncio
async def test_inv3_atomicity_failure_after_update_before_event_rollback(storage: Storage, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure after UPDATE before event insert rolls back entirely."""
    spec = _spec(1)
    spec_hash = compute_spec_hash(canonical_json(spec))

    run = Run(run_id=RunId("run_atom"), pipeline_id="pipe_inv", spec_hash=spec_hash, status=RunStatus.running, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "node_0", 1)

    initial_events_count = len(await read_db(storage, lambda conn: events.events_after(conn, run.run_id, limit=100)))

    def _crashing_insert(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Simulated crash right after UPDATE but before event insertion")

    monkeypatch.setattr("agent_runtime.storage.transitions.events.insert_event", _crashing_insert)

    with pytest.raises(RuntimeError, match="Simulated crash"):
        await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)

    node_db = await read_db(storage, lambda conn: nodes.get_node(conn, key))
    assert node_db is not None
    assert node_db.status == NodeStatus.pending
    assert len(await read_db(storage, lambda conn: events.events_after(conn, run.run_id, limit=100))) == initial_events_count

@pytest.mark.asyncio
async def test_inv4_conflict_and_stale_attempt_detection(storage: Storage) -> None:
    spec = _spec(1)
    spec_hash = compute_spec_hash(canonical_json(spec))

    run = Run(run_id=RunId("run_conf"), pipeline_id="pipe_inv", spec_hash=spec_hash, status=RunStatus.running, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "node_0", 1)

    # 1. Concurrent transitions via public API
    results = await asyncio.gather(
        apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine),
        apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, Exception)]
    failures = [r for r in results if isinstance(r, Exception)]

    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], InvalidTransition)

    # 2. Direct stale attempt check on update_node_status
    def _test_stale(tx: TransactionContext) -> bool:
        current = nodes.get_node(tx.conn, key)
        assert current is not None
        # Provide stale expected_attempt (attempt 999 does not exist)
        return nodes.update_node_status(
            tx.conn,
            key,
            expected_status=current.status,
            expected_attempt=999,
            update=nodes.NodeUpdate(status=NodeStatus.ready, attempt=2),
        )

    updated = await storage.write(_test_stale)
    assert updated is False, "update_node_status with stale expected_attempt must return False"

@pytest.mark.asyncio
async def test_inv5_concurrency_50_node_transitions(storage: Storage) -> None:
    """50 transitions on 50 different nodes in parallel: zero lock errors, monotonic seq without gaps."""
    total_nodes = 50
    spec = _spec(total_nodes)
    spec_hash = compute_spec_hash(canonical_json(spec))

    run = Run(run_id=RunId("run_conc50"), pipeline_id="pipe_inv", spec_hash=spec_hash, status=RunStatus.running, created_at=storage.clock.now())
    await create_run(storage, run, spec)

    tasks = [
        apply_node_transition(storage, NodeKey.of(run.run_id, f"node_{i}", 1), NodeTrigger.dependencies_satisfied, Actor.engine)
        for i in range(total_nodes)
    ]
    plans = await asyncio.gather(*tasks)
    assert len(plans) == total_nodes
    assert all(p.new_status == NodeStatus.ready for p in plans)

    all_db_nodes = await read_db(storage, lambda conn: nodes.list_nodes(conn, run.run_id))
    assert len(all_db_nodes) == total_nodes
    assert all(n.status == NodeStatus.ready for n in all_db_nodes)

    all_events = await read_db(storage, lambda conn: events.events_after(conn, run.run_id, after_seq=0, limit=200))
    seqs = [e.seq for e in all_events]
    assert seqs == list(range(1, len(seqs) + 1))


def test_inv6_process_crash_via_storage_hook(tmp_path: Path) -> None:
    home = tmp_path / "crash_test"
    child_code = textwrap.dedent(f"""
        import asyncio, os
        from agent_runtime.common.clock import SystemClock
        from agent_runtime.common.ids import RunId
        from agent_runtime.contracts.events import Actor
        from agent_runtime.contracts.pipeline import PipelineSpec, canonical_json, compute_spec_hash
        from agent_runtime.contracts.runtime import NodeKey, Run
        from agent_runtime.contracts.states import NodeStatus, NodeTrigger, RunStatus
        from agent_runtime.storage.database import open_storage
        from agent_runtime.storage.transitions import apply_node_transition, create_run
        import agent_runtime.storage.repositories.events as ev_repo

        async def main():
            spec = PipelineSpec.model_validate({{
                "schema_version": 1,
                "pipeline": {{"id": "p", "name": "P", "version": 1}},
                "nodes": [{{"id": "n0", "type": "input"}}],
            }})
            clock = SystemClock()
            async with open_storage(r"{home}", clock) as storage:
                run = Run(run_id=RunId("r_crash"), pipeline_id="p", spec_hash=compute_spec_hash(canonical_json(spec)), status=RunStatus.running, created_at=clock.now())
                await create_run(storage, run, spec)
                key = NodeKey.of(run.run_id, "n0", 1)

                def _crash_insert(*args, **kwargs):
                    os._exit(42)
                ev_repo.insert_event = _crash_insert

                await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)

        asyncio.run(main())
    """).strip()

    res = subprocess.run([sys.executable, "-c", child_code], capture_output=True, check=False)
    assert res.returncode == 42

    async def _verify() -> None:
        clock = MutableTestClock()
        async with open_storage(home, clock) as storage:
            key = NodeKey.of(RunId("r_crash"), "n0", 1)
            node_db = await read_db(storage, lambda conn: nodes.get_node(conn, key))
            assert node_db is not None
            assert node_db.status == NodeStatus.pending

    asyncio.run(_verify())

def test_inv7_schema_integrity_and_triggers(tmp_path: Path) -> None:
    db = tmp_path / "schema_inv.db"
    conn = connect_writer(db)
    migrate(conn)
    now = _now().isoformat()
    spec_hash = "7" * 64
    run_id = "r_schema"

    conn.execute("INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, '{}', ?);", (spec_hash, now))
    conn.execute("INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, pinned, created_at) VALUES (?, 'p', ?, 'created', '{}', 0, ?);", (run_id, spec_hash, now))

    # 1. Negative CHECK: invalid status across all tables raises sqlite3.IntegrityError
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, created_at) VALUES ('r_bad', 'p', ?, 'INVALID_STATUS', '{}', ?);", (spec_hash, now))

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO node_executions (run_id, node_id, iteration, status, attempt) VALUES (?, 'n', 1, 'INVALID_STATUS', 1);", (run_id,))

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO events (run_id, ts, type) VALUES (?, ?, 'invalid.event.type');", (run_id, now))

    # 2. Append-only events triggers: UPDATE and unauthorized DELETE strictly raise IntegrityError
    conn.execute("INSERT INTO events (run_id, ts, type) VALUES (?, ?, 'run.created');", (run_id, now))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE events SET type = 'run.transition' WHERE run_id = ?;", (run_id,))

    with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted while run exists"):
        conn.execute("DELETE FROM events WHERE run_id = ?;", (run_id,))

    # 3. DatabaseTooNew
    conn.execute("PRAGMA user_version = 999;")
    with pytest.raises(DatabaseTooNew):
        migrate(conn)
    conn.execute("PRAGMA user_version = 1;")

    # 4. Foreign application_id
    f_db = tmp_path / "foreign.db"
    f_conn = connect_writer(f_db)
    f_conn.execute("PRAGMA application_id = 99999;")
    f_conn.close()
    with pytest.raises(DatabaseCorrupted):
        connect_writer(f_db)

    conn.close()

@pytest.mark.asyncio
async def test_inv8_retention_pinned_protection_and_batching(storage: Storage) -> None:
    now = storage.clock.now()
    expired = now - timedelta(hours=1)
    r_unpinned = RunId("r_unpinned")
    r_pinned = RunId("r_pinned")

    await storage.write(lambda tx: runs.insert_run(tx.conn, Run(run_id=r_unpinned, pipeline_id="p", spec_hash="0"*64, status=RunStatus.running, created_at=now, pinned=False), spec_json="{}"))
    await storage.write(lambda tx: runs.insert_run(tx.conn, Run(run_id=r_pinned, pipeline_id="p", spec_hash="0"*64, status=RunStatus.running, created_at=now, pinned=True), spec_json="{}"))

    for i in range(7):
        p = PayloadRecord(payload_id=PayloadId(f"p_un_{i}"), run_id=r_unpinned, kind=PayloadKind.tool_args, content={}, created_at=expired, expires_at=expired)
        await storage.write(lambda tx, p=p: payloads.insert_payload(tx.conn, p))
    for i in range(3):
        p = PayloadRecord(payload_id=PayloadId(f"p_pin_{i}"), run_id=r_pinned, kind=PayloadKind.tool_args, content={}, created_at=expired, expires_at=expired)
        await storage.write(lambda tx, p=p: payloads.insert_payload(tx.conn, p))

    purged = await purge_expired_payloads(storage, batch_size=3)
    assert purged == 7

    for i in range(7):
        assert await read_db(storage, lambda conn, i=i: payloads.get_payload(conn, PayloadId(f"p_un_{i}"))) is None
    for i in range(3):
        assert await read_db(storage, lambda conn, i=i: payloads.get_payload(conn, PayloadId(f"p_pin_{i}"))) is not None

@pytest.mark.asyncio
async def test_inv9_create_run_validation_and_iteration(storage: Storage) -> None:
    spec = _spec(3)
    valid_hash = compute_spec_hash(canonical_json(spec))

    bad_run = Run(run_id=RunId("r_bad"), pipeline_id="pipe_inv", spec_hash="e" * 64, status=RunStatus.created, created_at=storage.clock.now())
    with pytest.raises(ValueError, match="Spec hash mismatch"):
        await create_run(storage, bad_run, spec)

    good_run = Run(run_id=RunId("r_good"), pipeline_id="pipe_inv", spec_hash=valid_hash, status=RunStatus.created, created_at=storage.clock.now())
    await create_run(storage, good_run, spec)

    node_list = await read_db(storage, lambda conn: nodes.list_nodes(conn, good_run.run_id))
    assert len(node_list) == 3
    for n in node_list:
        assert n.key.iteration == 1
        assert n.attempt == 1
        assert n.status == NodeStatus.pending


@pytest.mark.asyncio
async def test_clean_close_allows_directory_removal_on_windows(tmp_path: Path) -> None:
    """Storage close releases all file locks so directory can be deleted immediately."""
    home = tmp_path / "close_test"
    clock = MutableTestClock()
    async with open_storage(home, clock, num_readers=2) as storage:
        await storage.write(lambda tx: tx.conn.execute("CREATE TABLE t (x INT);"))

    # After exiting context manager, all connections are closed
    shutil.rmtree(home)
    assert not home.exists()


@pytest.mark.asyncio
async def test_reader_sees_commit_immediately_after_write(storage: Storage) -> None:
    """A reader call starting after write() returns is guaranteed to observe committed data."""
    await storage.write(lambda tx: tx.conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v INT);"))
    await storage.write(lambda tx: tx.conn.execute("INSERT INTO kv VALUES ('a', 42);"))

    val = await storage.read(lambda conn: conn.execute("SELECT v FROM kv WHERE k = 'a';").fetchone()[0])
    assert val == 42


@pytest.mark.asyncio
async def test_events_ts_non_decreasing_with_seq(storage: Storage) -> None:
    """Audit events have non-decreasing timestamps aligned with monotonic sequence numbers."""
    spec = _spec(1)
    spec_hash = compute_spec_hash(canonical_json(spec))
    run = Run(run_id=RunId("r_ts"), pipeline_id="pipe_inv", spec_hash=spec_hash, status=RunStatus.running, created_at=storage.clock.now())
    await create_run(storage, run, spec)
    key = NodeKey.of(run.run_id, "node_0", 1)

    await apply_node_transition(storage, key, NodeTrigger.dependencies_satisfied, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.started, Actor.engine)
    await apply_node_transition(storage, key, NodeTrigger.succeeded, Actor.engine, output=cast(JsonData, {"done": True}))

    evs = await read_db(storage, lambda conn: events.events_after(conn, run.run_id, after_seq=0, limit=100))
    for i in range(len(evs) - 1):
        assert evs[i].seq < evs[i + 1].seq
        assert evs[i].ts <= evs[i + 1].ts