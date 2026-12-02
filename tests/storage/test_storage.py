import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from agent_runtime.common.ids import ArtifactId, CallId, PayloadId, RunId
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
)
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolCallStatus, ToolEffect
from agent_runtime.state_machine.errors import IntentOpen
from agent_runtime.storage.connection import connect_reader, connect_writer
from agent_runtime.storage.errors import (
    DatabaseCorrupted,
    NestedTransactionError,
)
from agent_runtime.storage.migrations import (
    get_migration_sql,
    migrate,
)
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
from agent_runtime.storage.writer import SingleWriter


def _now() -> datetime:
    return datetime.now(UTC)


def _spec_hash() -> str:
    return "0" * 64


def _dummy_spec() -> PipelineSpec:
    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "pipe_test", "name": "Test Pipeline", "version": 1},
        "nodes": [
            {"id": "input_step", "type": "input"},
            {"id": "output_step", "type": "output"},
        ],
    })


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    p = tmp_path / "test_runtime.db"
    conn = connect_writer(p)
    migrate(conn)
    conn.close()
    return p


def test_migration_sql_hash() -> None:
    sql = get_migration_sql("0001_initial.sql")
    actual_hash = hashlib.sha256(sql.encode("utf-8")).hexdigest()
    assert actual_hash == hashlib.sha256(get_migration_sql().encode("utf-8")).hexdigest()


def test_enum_synchronization_with_db(db_path: Path) -> None:
    conn = connect_writer(db_path)
    spec_hash = _spec_hash()

    conn.execute(
        "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, '{}', ?) ON CONFLICT DO NOTHING;",
        (spec_hash, _now().isoformat()),
    )

    for status in RunStatus:
        conn.execute(
            """
            INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, pinned, created_at)
            VALUES (?, 'p', ?, ?, '{}', 0, ?);
            """,
            (f"run_{status.value}", spec_hash, status.value, _now().isoformat()),
        )

    with pytest.raises(Exception):
        conn.execute(
            """
            INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, pinned, created_at)
            VALUES ('bad_run', 'p', ?, 'invalid_status', '{}', 0, ?);
            """,
            (spec_hash, _now().isoformat()),
        )


def test_connection_pragmas(db_path: Path) -> None:
    writer = connect_writer(db_path)
    cur = writer.execute("PRAGMA synchronous;")
    assert cur.fetchone()[0] == 2  # FULL = 2

    reader = connect_reader(db_path)
    cur = reader.execute("PRAGMA query_only;")
    assert cur.fetchone()[0] == 1  # ON

    with pytest.raises(Exception):
        reader.execute("CREATE TABLE test_fail (id INT);")

    foreign_db = db_path.parent / "foreign.db"
    raw_conn = connect_writer(foreign_db)
    raw_conn.execute("PRAGMA application_id = 12345;")
    raw_conn.close()

    with pytest.raises(DatabaseCorrupted):
        connect_writer(foreign_db)


@pytest.mark.asyncio
async def test_single_writer_transactions(db_path: Path) -> None:
    conn = connect_writer(db_path)
    writer = SingleWriter(conn)

    async with writer.transaction():
        with pytest.raises(NestedTransactionError):
            async with writer.transaction():
                pass

    run_id = RunId("run_cancel_test")

    async def _failing_task():
        async with writer.transaction() as tx_conn:
            runs.insert_run(
                tx_conn,
                Run(
                    run_id=run_id,
                    pipeline_id="p1",
                    spec_hash="1" * 64,
                    status=RunStatus.created,
                    created_at=_now(),
                ),
                spec_json="{}",
            )
            raise asyncio.CancelledError()

    task = asyncio.create_task(_failing_task())
    with pytest.raises(asyncio.CancelledError):
        await task

    assert runs.get_run(conn, run_id) is None


def test_events_append_only_triggers(db_path: Path) -> None:
    conn = connect_writer(db_path)
    now = _now().isoformat()
    run_id = "run_trg_test"
    spec_hash = "2" * 64

    conn.execute(
        "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, '{}', ?) ON CONFLICT DO NOTHING;",
        (spec_hash, now),
    )
    conn.execute(
        "INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, pinned, created_at) VALUES (?, 'p', ?, 'created', '{}', 0, ?);",
        (run_id, spec_hash, now),
    )
    conn.execute(
        "INSERT INTO events (run_id, ts, type) VALUES (?, ?, 'run.created');",
        (run_id, now),
    )

    with pytest.raises(Exception) as exc:
        conn.execute("UPDATE events SET type = 'run.transition' WHERE run_id = ?;", (run_id,))
    assert "append-only" in str(exc.value)

    with pytest.raises(Exception) as exc:
        conn.execute("DELETE FROM events WHERE run_id = ?;", (run_id,))
    assert "cannot be deleted while run exists" in str(exc.value)

    runs.delete_run(conn, RunId(run_id))
    cur = conn.execute("SELECT count(*) FROM events WHERE run_id = ?;", (run_id,))
    assert cur.fetchone()[0] == 0


@pytest.mark.asyncio
async def test_retention_purge_pinned_protection(db_path: Path) -> None:
    conn = connect_writer(db_path)
    writer = SingleWriter(conn)
    t0 = _now()
    past = t0 - timedelta(days=1)

    run_unpinned = RunId("run_regular")
    run_pinned = RunId("run_pinned")

    runs.insert_run(
        conn,
        Run(
            run_id=run_unpinned,
            pipeline_id="p",
            spec_hash="3" * 64,
            status=RunStatus.running,
            created_at=t0,
            pinned=False,
        ),
        spec_json="{}",
    )
    runs.insert_run(
        conn,
        Run(
            run_id=run_pinned,
            pipeline_id="p",
            spec_hash="4" * 64,
            status=RunStatus.running,
            created_at=t0,
            pinned=True,
        ),
        spec_json="{}",
    )

    p_unpinned = PayloadRecord(
        payload_id=PayloadId("p_reg"),
        run_id=run_unpinned,
        kind=PayloadKind.llm_prompt,
        content={"q": 1},
        created_at=past - timedelta(hours=1),
        expires_at=past,
    )
    p_pinned = PayloadRecord(
        payload_id=PayloadId("p_pin"),
        run_id=run_pinned,
        kind=PayloadKind.llm_prompt,
        content={"q": 2},
        created_at=past - timedelta(hours=1),
        expires_at=past,
    )
    payloads.insert_payload(conn, p_unpinned)
    payloads.insert_payload(conn, p_pinned)

    purged_count = await purge_expired_payloads(writer, now=t0)
    assert purged_count == 1

    assert payloads.get_payload(conn, PayloadId("p_reg")) is None
    assert payloads.get_payload(conn, PayloadId("p_pin")) is not None


@pytest.mark.asyncio
async def test_transitions_orchestration(db_path: Path) -> None:
    conn = connect_writer(db_path)
    writer = SingleWriter(conn)
    now = _now()
    spec = _dummy_spec()
    spec_hash = compute_spec_hash(canonical_json(spec))

    run = Run(
        run_id=RunId("run_orch"),
        pipeline_id="pipe_test",
        spec_hash=spec_hash,
        status=RunStatus.created,
        created_at=now,
    )

    # 1. create_run
    created = await create_run(writer, run, spec, now)
    assert created.status == RunStatus.created

    node_rows = nodes.list_nodes(conn, run.run_id)
    assert len(node_rows) == 2
    assert all(n.status == NodeStatus.pending for n in node_rows)

    evs = events.events_after(conn, run.run_id, after_seq=0)
    assert len(evs) == 3  # 1 run.created + 2 node.created

    # 2. apply_run_transition
    run_plan = await apply_run_transition(writer, run.run_id, RunTrigger.started, Actor.engine, now)
    assert run_plan.new_status == RunStatus.running
    db_run = runs.get_run(conn, run.run_id)
    assert db_run is not None
    assert db_run.status == RunStatus.running

    # 3. apply_node_transition
    key = NodeKey.of(run.run_id, "input_step", 1)
    node_plan = await apply_node_transition(writer, key, NodeTrigger.dependencies_satisfied, Actor.engine, now)
    assert node_plan.new_status == NodeStatus.ready
    db_node = nodes.get_node(conn, key)
    assert db_node is not None
    assert db_node.status == NodeStatus.ready

    # 4. create_iteration_rows
    await create_iteration_rows(writer, run.run_id, ["input_step"], iteration=2, now=now)
    key_iter2 = NodeKey.of(run.run_id, "input_step", 2)
    db_iter2 = nodes.get_node(conn, key_iter2)
    assert db_iter2 is not None
    assert db_iter2.status == NodeStatus.pending


@pytest.mark.asyncio
async def test_spec_hash_mismatch_in_create_run_rejected(db_path: Path) -> None:
    conn = connect_writer(db_path)
    writer = SingleWriter(conn)
    spec = _dummy_spec()

    # Mismatched spec hash
    bad_run = Run(
        run_id=RunId("run_bad_hash"),
        pipeline_id="pipe_test",
        spec_hash="f" * 64,
        status=RunStatus.created,
        created_at=_now(),
    )
    with pytest.raises(ValueError) as exc:
        await create_run(writer, bad_run, spec, _now())
    assert "Spec hash mismatch" in str(exc.value)


@pytest.mark.asyncio
async def test_intent_guard_fresh_snapshot_in_transaction(db_path: Path) -> None:
    """Ensure apply_node_transition detects open intents created concurrently and blocks completion."""
    conn = connect_writer(db_path)
    writer = SingleWriter(conn)
    now = _now()
    spec = _dummy_spec()
    spec_hash = compute_spec_hash(canonical_json(spec))

    run = Run(
        run_id=RunId("run_guard"),
        pipeline_id="pipe_test",
        spec_hash=spec_hash,
        status=RunStatus.running,
        created_at=now,
    )
    await create_run(writer, run, spec, now)
    key = NodeKey.of(run.run_id, "input_step", 1)

    # Move node to running
    await apply_node_transition(writer, key, NodeTrigger.dependencies_satisfied, Actor.engine, now)
    await apply_node_transition(writer, key, NodeTrigger.started, Actor.engine, now)

    # Concurrently register open tool intent
    call_rec = ToolCallRecord(
        call_id=CallId("call_guard_1"),
        run_id=run.run_id,
        node_id="input_step",
        iteration=1,
        attempt=1,
        tool="db_tool",
        operation="mutate",
        effect=ToolEffect.write,
        status=ToolCallStatus.intent,
        intent_at=now,
    )
    await tool_calls.record_tool_intent(writer, call_rec, now)

    # Attempting to mark node succeeded MUST fail via IntentOpen because fresh snapshot detects open intent
    with pytest.raises(IntentOpen):
        await apply_node_transition(
            writer,
            key,
            NodeTrigger.succeeded,
            Actor.engine,
            now,
            output=cast(JsonData, {"done": True}),
        )


@pytest.mark.asyncio
async def test_full_tool_call_lifecycle_and_events(db_path: Path) -> None:
    """Ensure tool_calls and events tables maintain full parity across the lifecycle."""
    conn = connect_writer(db_path)
    writer = SingleWriter(conn)
    now = _now()
    run_id = RunId("run_tool_life")
    spec_hash = _spec_hash()

    runs.insert_run(
        conn,
        Run(run_id=run_id, pipeline_id="p", spec_hash=spec_hash, status=RunStatus.running, created_at=now),
        spec_json="{}",
    )

    args_payload = PayloadRecord(
        payload_id=PayloadId("p_args_1"),
        run_id=run_id,
        kind=PayloadKind.tool_args,
        content={"arg": 1},
        created_at=now,
    )
    call_rec = ToolCallRecord(
        call_id=CallId("call_life_1"),
        run_id=run_id,
        node_id="step_1",
        iteration=1,
        attempt=1,
        tool="writer_tool",
        operation="execute",
        effect=ToolEffect.write,
        status=ToolCallStatus.intent,
        intent_at=now,
        args_payload_id=args_payload.payload_id,
    )

    # 1. Intent phase
    await tool_calls.record_tool_intent(writer, call_rec, now, args_payload=args_payload)
    assert payloads.get_payload(conn, args_payload.payload_id) is not None
    evs = events.events_after(conn, run_id, after_seq=0)
    assert len(evs) == 1
    assert evs[0].type == EventType.tool_intent

    # 2. Result phase
    res_payload = PayloadRecord(
        payload_id=PayloadId("p_res_1"),
        run_id=run_id,
        kind=PayloadKind.tool_result,
        content={"status": "ok"},
        created_at=now,
    )
    await tool_calls.record_tool_result(writer, call_rec.call_id, now, result_payload=res_payload)
    assert payloads.get_payload(conn, res_payload.payload_id) is not None
    stored_call = tool_calls.get_tool_call(conn, call_rec.call_id)
    assert stored_call is not None and stored_call.status == ToolCallStatus.succeeded

    evs = events.events_after(conn, run_id, after_seq=1)
    assert len(evs) == 1
    assert evs[0].type == EventType.tool_result


def test_edge_traversals_repository(db_path: Path) -> None:
    conn = connect_writer(db_path)
    run_id = RunId("run_edges")
    now = _now().isoformat()
    spec_hash = _spec_hash()

    conn.execute(
        "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, '{}', ?) ON CONFLICT DO NOTHING;",
        (spec_hash, now),
    )
    conn.execute(
        "INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, pinned, created_at) VALUES (?, 'p', ?, 'running', '{}', 0, ?);",
        (run_id, spec_hash, now),
    )

    assert edges.get_edge_traversal(conn, run_id, edge_index=0) == 0

    count1 = edges.increment_edge_traversal(conn, run_id, edge_index=0)
    assert count1 == 1

    count2 = edges.increment_edge_traversal(conn, run_id, edge_index=0)
    assert count2 == 2

    count_other = edges.increment_edge_traversal(conn, run_id, edge_index=1)
    assert count_other == 1

    traversals = edges.list_edge_traversals(conn, run_id)
    assert traversals == {0: 2, 1: 1}