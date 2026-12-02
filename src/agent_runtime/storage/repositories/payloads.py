import json
import sqlite3

from agent_runtime.common.ids import PayloadId, RunId
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord


def insert_payload(conn: sqlite3.Connection, record: PayloadRecord) -> None:
    conn.execute(
        """
        INSERT INTO payloads (payload_id, run_id, kind, content, created_at, expires_at)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        (
            record.payload_id,
            record.run_id,
            record.kind.value,
            json.dumps(record.content),
            record.created_at.isoformat(),
            record.expires_at.isoformat() if record.expires_at else None,
        ),
    )


def get_payload(conn: sqlite3.Connection, payload_id: PayloadId) -> PayloadRecord | None:
    cursor = conn.execute(
        "SELECT payload_id, run_id, kind, content, created_at, expires_at FROM payloads WHERE payload_id = ?;",
        (payload_id,),
    )
    row = cursor.fetchone()
    if not row:
        return None
    return PayloadRecord(
        payload_id=PayloadId(row[0]),
        run_id=RunId(row[1]),
        kind=PayloadKind(row[2]),
        content=json.loads(row[3]),
        created_at=row[4],
        expires_at=row[5],
    )