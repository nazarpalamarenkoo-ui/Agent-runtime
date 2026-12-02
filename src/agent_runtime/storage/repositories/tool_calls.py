import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime

from agent_runtime.common.ids import CallId, PayloadId, RunId
from agent_runtime.contracts.agent import OperationName
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.events import (
    EventDraft,
    EventType,
    ToolIntentData,
    ToolResultData,
)
from agent_runtime.contracts.payloads import PayloadRecord
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolCallStatus, ToolEffect
from agent_runtime.storage.repositories import events, payloads
from agent_runtime.storage.writer import TransactionContext, WriterThread


def insert_tool_call(conn: sqlite3.Connection, record: ToolCallRecord) -> None:
    error_json = json.dumps(record.error.model_dump(mode="json")) if record.error else None
    conn.execute(
        """
        INSERT INTO tool_calls (
            call_id, run_id, node_id, iteration, attempt, tool, operation, effect, status, intent_at, finished_at, args_payload_id, result_payload_id, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(call_id) DO UPDATE SET
            status = excluded.status,
            intent_at = excluded.intent_at,
            finished_at = excluded.finished_at,
            args_payload_id = excluded.args_payload_id,
            result_payload_id = excluded.result_payload_id,
            error = excluded.error;
        """,
        (
            record.call_id,
            record.run_id,
            record.node_id,
            record.iteration,
            record.attempt,
            record.tool,
            record.operation,
            record.effect.value,
            record.status.value,
            record.intent_at.isoformat() if record.intent_at else None,
            record.finished_at.isoformat() if record.finished_at else None,
            record.args_payload_id,
            record.result_payload_id,
            error_json,
        ),
    )


async def record_tool_intent(
    writer: WriterThread,
    record: ToolCallRecord,
    now: datetime | None = None,
    args_payload: PayloadRecord | None = None,
) -> None:
    """Atomically writes tool intent row, optional payload, and tool.intent event."""
    if record.status != ToolCallStatus.intent:
        raise ValueError("record_tool_intent expects record status 'intent'")

    def _job(tx: TransactionContext) -> None:
        ts = now or tx.now
        if args_payload is not None:
            payloads.insert_payload(tx.conn, args_payload)

        insert_tool_call(tx.conn, record)

        event_data = ToolIntentData(
            call_id=record.call_id,
            tool=record.tool,
            operation=record.operation,
            effect=record.effect,
        )
        events.insert_event(
            tx.conn,
            EventDraft(
                type=EventType.tool_intent,
                run_id=record.run_id,
                node_id=record.node_id,
                iteration=record.iteration,
                attempt=record.attempt,
                data=event_data,
                payload_id=record.args_payload_id,
            ),
            ts,
        )

    await writer.write(_job)


async def record_tool_result(
    writer: WriterThread,
    call_id: CallId,
    now: datetime | None = None,
    result_payload: PayloadRecord | None = None,
) -> None:
    """Atomically records tool completion (succeeded), optional payload, and tool.result event."""
    def _job(tx: TransactionContext) -> None:
        ts = now or tx.now
        if result_payload is not None:
            payloads.insert_payload(tx.conn, result_payload)

        result_payload_id = result_payload.payload_id if result_payload else None

        cursor = tx.conn.execute(
            """
            UPDATE tool_calls
            SET status = 'succeeded', finished_at = ?, result_payload_id = ?
            WHERE call_id = ? AND status = 'intent'
            RETURNING run_id, node_id, iteration, attempt;
            """,
            (ts.isoformat(), result_payload_id, call_id),
        )
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Cannot complete tool call {call_id}: not found or not in 'intent' status")

        run_id, node_id, iteration, attempt = row
        event_data = ToolResultData(
            call_id=call_id,
            status=ToolCallStatus.succeeded,
            result_payload_id=result_payload_id,
            error=None,
        )
        events.insert_event(
            tx.conn,
            EventDraft(
                type=EventType.tool_result,
                run_id=RunId(run_id),
                node_id=node_id,
                iteration=iteration,
                attempt=attempt,
                data=event_data,
                payload_id=result_payload_id,
            ),
            ts,
        )

    await writer.write(_job)


async def record_tool_failure(
    writer: WriterThread,
    call_id: CallId,
    error: StructuredError,
    now: datetime | None = None,
    result_payload: PayloadRecord | None = None,
) -> None:
    """Atomically records tool failure, optional payload, and tool.failed event."""
    def _job(tx: TransactionContext) -> None:
        ts = now or tx.now
        if result_payload is not None:
            payloads.insert_payload(tx.conn, result_payload)

        result_payload_id = result_payload.payload_id if result_payload else None
        error_json = json.dumps(error.model_dump(mode="json"))

        cursor = tx.conn.execute(
            """
            UPDATE tool_calls
            SET status = 'failed', finished_at = ?, error = ?, result_payload_id = ?
            WHERE call_id = ? AND status = 'intent'
            RETURNING run_id, node_id, iteration, attempt;
            """,
            (ts.isoformat(), error_json, result_payload_id, call_id),
        )
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Cannot fail tool call {call_id}: not found or not in 'intent' status")

        run_id, node_id, iteration, attempt = row
        event_data = ToolResultData(
            call_id=call_id,
            status=ToolCallStatus.failed,
            result_payload_id=result_payload_id,
            error=error,
        )
        events.insert_event(
            tx.conn,
            EventDraft(
                type=EventType.tool_failed,
                run_id=RunId(run_id),
                node_id=node_id,
                iteration=iteration,
                attempt=attempt,
                error_code=error.code,
                data=event_data,
                payload_id=result_payload_id,
            ),
            ts,
        )

    await writer.write(_job)


def get_tool_call(conn: sqlite3.Connection, call_id: CallId) -> ToolCallRecord | None:
    cursor = conn.execute(
        """
        SELECT call_id, run_id, node_id, iteration, attempt, tool, operation, effect, status, intent_at, finished_at, args_payload_id, result_payload_id, error
        FROM tool_calls WHERE call_id = ?;
        """,
        (call_id,),
    )
    r = cursor.fetchone()
    if not r:
        return None
    return ToolCallRecord(
        call_id=CallId(r[0]),
        run_id=RunId(r[1]),
        node_id=r[2],
        iteration=r[3],
        attempt=r[4],
        tool=r[5],
        operation=r[6],
        effect=ToolEffect(r[7]),
        status=ToolCallStatus(r[8]),
        intent_at=r[9],
        finished_at=r[10],
        args_payload_id=PayloadId(r[11]) if r[11] else None,
        result_payload_id=PayloadId(r[12]) if r[12] else None,
        error=StructuredError.model_validate(json.loads(r[13])) if r[13] else None,
    )


def open_tool_calls(conn: sqlite3.Connection, run_id: RunId | None = None) -> list[ToolCallRecord]:
    query = """
        SELECT call_id, run_id, node_id, iteration, attempt, tool, operation, effect, status, intent_at, finished_at, args_payload_id, result_payload_id, error
        FROM tool_calls
        WHERE status = 'intent'
    """
    params: list[object] = []
    if run_id:
        query += " AND run_id = ?"
        params.append(run_id)

    cursor = conn.execute(query, params)
    return [
        ToolCallRecord(
            call_id=CallId(r[0]),
            run_id=RunId(r[1]),
            node_id=r[2],
            iteration=r[3],
            attempt=r[4],
            tool=r[5],
            operation=r[6],
            effect=ToolEffect(r[7]),
            status=ToolCallStatus.intent,
            intent_at=r[9],
            finished_at=r[10],
            args_payload_id=PayloadId(r[11]) if r[11] else None,
            result_payload_id=PayloadId(r[12]) if r[12] else None,
            error=StructuredError.model_validate(json.loads(r[13])) if r[13] else None,
        )
        for r in cursor.fetchall()
    ]


def open_tool_calls_for_node(conn: sqlite3.Connection, key: NodeKey) -> list[ToolCallRecord]:
    cursor = conn.execute(
        """
        SELECT call_id, run_id, node_id, iteration, attempt, tool, operation, effect, status, intent_at, finished_at, args_payload_id, result_payload_id, error
        FROM tool_calls
        WHERE run_id = ? AND node_id = ? AND iteration = ? AND status = 'intent';
        """,
        (key.run_id, key.node_id, key.iteration),
    )
    return [
        ToolCallRecord(
            call_id=CallId(r[0]),
            run_id=RunId(r[1]),
            node_id=r[2],
            iteration=r[3],
            attempt=r[4],
            tool=r[5],
            operation=r[6],
            effect=ToolEffect(r[7]),
            status=ToolCallStatus.intent,
            intent_at=r[9],
            finished_at=r[10],
            args_payload_id=PayloadId(r[11]) if r[11] else None,
            result_payload_id=PayloadId(r[12]) if r[12] else None,
            error=StructuredError.model_validate(json.loads(r[13])) if r[13] else None,
        )
        for r in cursor.fetchall()
    ]


def abandon_tool_calls(
    conn: sqlite3.Connection,
    call_ids: Sequence[CallId],
    finished_at: datetime,
) -> None:
    if not call_ids:
        return

    for call_id in call_ids:
        cursor = conn.execute(
            """
            UPDATE tool_calls
            SET status = 'abandoned', finished_at = ?
            WHERE call_id = ? AND status = 'intent'
            RETURNING run_id, node_id, iteration, attempt;
            """,
            (finished_at.isoformat(), call_id),
        )
        row = cursor.fetchone()
        if row:
            run_id, node_id, iteration, attempt = row
            event_data = ToolResultData(
                call_id=call_id,
                status=ToolCallStatus.abandoned,
                result_payload_id=None,
                error=None,
            )
            events.insert_event(
                conn,
                EventDraft(
                    type=EventType.tool_abandoned,
                    run_id=RunId(run_id),
                    node_id=node_id,
                    iteration=iteration,
                    attempt=attempt,
                    data=event_data,
                ),
                finished_at,
            )
            
def has_completed_mutations(
    conn: sqlite3.Connection,
    key: NodeKey,
    attempt: int,
) -> bool:
    """Returns True if any write or destructive tool call succeeded in this attempt."""
    cursor = conn.execute(
        """
        SELECT 1 FROM tool_calls
        WHERE run_id = ? AND node_id = ? AND iteration = ? AND attempt = ?
          AND effect IN ('write', 'destructive')
          AND status = 'succeeded'
        LIMIT 1;
        """,
        (key.run_id, key.node_id, key.iteration, attempt),
    )
    return cursor.fetchone() is not None