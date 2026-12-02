import json
import sqlite3
from datetime import datetime
from typing import Any

from agent_runtime.common.ids import PayloadId, RunId
from agent_runtime.contracts.base import StrictModel
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.events import (
    Event,
    EventData,
    EventDraft,
    EventType,
    NodeTransitionData,
    RunTransitionData,
    ToolIntentData,
    ToolResultData,
)


def _deserialize_event_data(event_type: EventType, raw: Any) -> EventData:
    if raw is None or not isinstance(raw, dict):
        return raw

    match event_type:
        case EventType.node_transition:
            return NodeTransitionData.model_validate(raw)
        case EventType.run_transition:
            return RunTransitionData.model_validate(raw)
        case EventType.tool_intent:
            return ToolIntentData.model_validate(raw)
        case EventType.tool_result | EventType.tool_failed | EventType.tool_abandoned:
            return ToolResultData.model_validate(raw)
        case _:
            return raw


def insert_event(conn: sqlite3.Connection, draft: EventDraft, ts: datetime) -> Event:
    if isinstance(draft.data, StrictModel):
        data_json = json.dumps(draft.data.model_dump(mode="json"))
    elif draft.data is not None:
        data_json = json.dumps(draft.data)
    else:
        data_json = None

    cursor = conn.execute(
        """
        INSERT INTO events (run_id, ts, type, node_id, iteration, attempt, error_code, data, payload_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING seq;
        """,
        (
            draft.run_id,
            ts.isoformat(),
            draft.type.value,
            draft.node_id,
            draft.iteration,
            draft.attempt,
            draft.error_code.value if draft.error_code else None,
            data_json,
            draft.payload_id,
        ),
    )
    seq = cursor.fetchone()[0]

    return Event(
        seq=seq,
        ts=ts,
        type=draft.type,
        run_id=draft.run_id,
        node_id=draft.node_id,
        iteration=draft.iteration,
        attempt=draft.attempt,
        error_code=draft.error_code,
        data=draft.data,
        payload_id=draft.payload_id,
    )


def events_after(
    conn: sqlite3.Connection,
    run_id: RunId | None = None,
    after_seq: int = 0,
    limit: int = 100,
) -> list[Event]:
    if run_id is not None:
        cursor = conn.execute(
            """
            SELECT seq, ts, type, run_id, node_id, iteration, attempt, error_code, data, payload_id
            FROM events
            WHERE run_id = ? AND seq > ?
            ORDER BY seq ASC
            LIMIT ?;
            """,
            (run_id, after_seq, limit),
        )
    else:
        cursor = conn.execute(
            """
            SELECT seq, ts, type, run_id, node_id, iteration, attempt, error_code, data, payload_id
            FROM events
            WHERE seq > ?
            ORDER BY seq ASC
            LIMIT ?;
            """,
            (after_seq, limit),
        )

    result: list[Event] = []
    for r in cursor.fetchall():
        event_type = EventType(r[2])
        raw_data = json.loads(r[8]) if r[8] else None
        parsed_data = _deserialize_event_data(event_type, raw_data)

        result.append(
            Event(
                seq=r[0],
                ts=r[1],
                type=event_type,
                run_id=RunId(r[3]),
                node_id=r[4] if r[4] else None,
                iteration=r[5],
                attempt=r[6],
                error_code=ErrorCode(r[7]) if r[7] else None,
                data=parsed_data,
                payload_id=PayloadId(r[9]) if r[9] else None,
            )
        )
    return result