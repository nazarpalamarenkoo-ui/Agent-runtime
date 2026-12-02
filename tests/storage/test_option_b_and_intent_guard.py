import asyncio
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from agent_runtime.common.clock import Clock
from agent_runtime.common.ids import CallId, RunId
from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.errors import ErrorCode, create_structured_error
from agent_runtime.contracts.pipeline import (
    PipelineSpec,
    canonical_json,
    compute_spec_hash,
)
from agent_runtime.contracts.runtime import NodeKey, Run
from agent_runtime.contracts.states import NodeStatus, NodeTrigger, RunStatus
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolCallStatus, ToolEffect
from agent_runtime.state_machine.errors import IntentOpen, MissingTransitionData
from agent_runtime.state_machine.planner import (
    NodeSnapshot,
    check_intent_guard,
    plan_node_transition,
)
from agent_runtime.state_machine.tables import NODE_TRANSITIONS
from agent_runtime.storage.database import Storage, open_storage
from agent_runtime.storage.errors import WriterBusy
from agent_runtime.storage.repositories import nodes, runs, tool_calls
from agent_runtime.storage.transitions import (
    apply_node_transition,
    create_run,
)
from agent_runtime.storage.writer import TransactionContext, WriterThread


class MutableTestClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> None:
        self._now += delta


def _dummy_spec() -> PipelineSpec:
    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "p_test", "name": "Test", "version": 1},
        "nodes": [
            {"id": "n1", "type": "input"},
            {"id": "n2", "type": "output"},
        ],
    })

@pytest.mark.asyncio
async def test_writer_thread_queue_cancellation(tmp_path: Path) -> None:
    """If write is cancelled while waiting in the thread queue, the task never runs."""
    clock = MutableTestClock()
    db_file = tmp_path / "cancel_queue.db"
    writer = WriterThread(db_file, clock)

    task_a_unblock = threading.Event()
    task_b_executed = False

    def _blocking_task(tx: TransactionContext) -> None:
        task_a_unblock.wait(timeout=5.0)

    def _task_b(tx: TransactionContext) -> None:
        nonlocal task_b_executed
        task_b_executed = True

    # 1. Start blocking Task A
    fut_a = asyncio.create_task(writer.write(_blocking_task))
    await asyncio.sleep(0.05)

    # 2. Enqueue Task B and cancel it before Task A unblocks
    fut_b = asyncio.create_task(writer.write(_task_b))
    await asyncio.sleep(0.01)
    fut_b.cancel()

    with pytest.raises(asyncio.CancelledError):
        await fut_b

    # 3. Unblock Task A
    task_a_unblock.set()
    await fut_a

    # 4. Task B must NOT have been executed
    assert not task_b_executed
    await writer.close()


@pytest.mark.asyncio
async def test_writer_thread_running_cancellation_commits(tmp_path: Path) -> None:
    """If write is cancelled while executing in the thread, transaction completes and commits."""
    clock = MutableTestClock()
    db_file = tmp_path / "cancel_running.db"
    writer = WriterThread(db_file, clock)

    task_started = threading.Event()
    task_allow_commit = threading.Event()

    def _mutating_task(tx: TransactionContext) -> None:
        tx.conn.execute(
            "CREATE TABLE IF NOT EXISTS sample (id INT PRIMARY KEY, val TEXT);"
        )
        tx.conn.execute("INSERT INTO sample VALUES (1, 'persisted');")
        task_started.set()
        task_allow_commit.wait(timeout=5.0)

    # Launch task
    fut = asyncio.create_task(writer.write(_mutating_task))
    # Wait until it enters thread execution
    while not task_started.is_set():
        await asyncio.sleep(0.01)

    # Cancel caller task while transaction is in-flight
    fut.cancel()
    with pytest.raises(asyncio.CancelledError):
        await fut

    # Allow worker thread to finish COMMIT
    task_allow_commit.set()

    # Re-read state in writer thread: row must exist and be committed!
    def _read_check(tx: TransactionContext) -> str:
        cur = tx.conn.execute("SELECT val FROM sample WHERE id = 1;")
        return cur.fetchone()[0]

    val = await writer.write(_read_check)
    assert val == "persisted"
    await writer.close()


@pytest.mark.asyncio
async def test_readers_pool_snapshot_isolation(tmp_path: Path) -> None:
    """Readers see committed data and operate within an isolated transaction snapshot."""
    clock = MutableTestClock()
    async with open_storage(tmp_path, clock, num_readers=2) as storage:
        def _setup(tx: TransactionContext) -> None:
            tx.conn.execute("CREATE TABLE test_data (id INT PRIMARY KEY, val INT);")
            tx.conn.execute("INSERT INTO test_data VALUES (1, 100);")

        await storage.write(_setup)

        def _reader_query(conn) -> int:
            cur = conn.execute("SELECT val FROM test_data WHERE id = 1;")
            return cur.fetchone()[0]

        val = await storage.read(_reader_query)
        assert val == 100

@pytest.mark.parametrize("status, trigger", list(NODE_TRANSITIONS.transitions.keys()))
def test_exhaustive_intent_guard_matrix(status: NodeStatus, trigger: NodeTrigger) -> None:
    if status == NodeStatus.running:
        if trigger in (NodeTrigger.crash_with_intent, NodeTrigger.outcome_unknown):
            # Allowed ONLY with intent
            check_intent_guard(status, trigger, has_open_intent=True)
            with pytest.raises(MissingTransitionData):
                check_intent_guard(status, trigger, has_open_intent=False)
        else:
            # 7 triggers (succeeded, retryable_error, fatal_error, cancel_requested, crash_no_intent, auth_blocked, approval_requested)
            # Allowed ONLY without intent
            check_intent_guard(status, trigger, has_open_intent=False)
            with pytest.raises(IntentOpen):
                check_intent_guard(status, trigger, has_open_intent=True)

    elif status == NodeStatus.indeterminate:
        # All 4 indeterminate transitions are allowed both with and without intent
        check_intent_guard(status, trigger, has_open_intent=True)
        check_intent_guard(status, trigger, has_open_intent=False)

    else:
        # In all other states, having an open intent is strictly forbidden
        check_intent_guard(status, trigger, has_open_intent=False)
        with pytest.raises(IntentOpen):
            check_intent_guard(status, trigger, has_open_intent=True)