import json
import sqlite3
from typing import Any, Sequence

from agent_runtime.common.ids import RunId
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.runtime import Run
from agent_runtime.contracts.states import RunStatus
from agent_runtime.state_machine.planner import RunUpdate


def _row_to_run(row: tuple[Any, ...]) -> Run:
    return Run(
        run_id=RunId(row[0]),
        pipeline_id=row[1],
        spec_hash=row[2],
        status=RunStatus(row[3]),
        input=json.loads(row[4]),
        workspace=row[5],
        pinned=bool(row[6]),
        created_at=row[7],
        started_at=row[8],
        finished_at=row[9],
        error=StructuredError.model_validate(json.loads(row[10])) if row[10] else None,
    )


def insert_run(
    conn: sqlite3.Connection,
    run: Run,
    spec_json: str,
    schemas_json: str = "{}",
) -> None:
    conn.execute(
        """
        INSERT INTO spec_snapshots (spec_hash, spec_json, schemas_json, created_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(spec_hash) DO UPDATE SET
            schemas_json = CASE
                WHEN spec_snapshots.schemas_json = '{}' THEN excluded.schemas_json
                ELSE spec_snapshots.schemas_json
            END;
        """,
        (run.spec_hash, spec_json, schemas_json, run.created_at.isoformat()),
    )

    error_json = json.dumps(run.error.model_dump(mode="json")) if run.error else None
    conn.execute(
        """
        INSERT INTO runs (
            run_id, pipeline_id, spec_hash, status, input, workspace, pinned, created_at, started_at, finished_at, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            run.run_id,
            run.pipeline_id,
            run.spec_hash,
            run.status.value,
            json.dumps(run.input),
            run.workspace,
            1 if run.pinned else 0,
            run.created_at.isoformat(),
            run.started_at.isoformat() if run.started_at else None,
            run.finished_at.isoformat() if run.finished_at else None,
            error_json,
        ),
    )


def get_run(conn: sqlite3.Connection, run_id: RunId) -> Run | None:
    cursor = conn.execute(
        """
        SELECT run_id, pipeline_id, spec_hash, status, input, workspace, pinned, created_at, started_at, finished_at, error
        FROM runs WHERE run_id = ?;
        """,
        (run_id,),
    )
    row = cursor.fetchone()
    if not row:
        return None
    return _row_to_run(row)


def update_run_status(
    conn: sqlite3.Connection,
    run_id: RunId,
    expected_status: RunStatus,
    update: RunUpdate,
) -> bool:
    error_json = json.dumps(update.error.model_dump(mode="json")) if update.error else None
    cursor = conn.execute(
        """
        UPDATE runs
        SET status = ?, started_at = coalesce(started_at, ?), finished_at = ?, error = ?
        WHERE run_id = ? AND status = ?;
        """,
        (
            update.status.value,
            update.started_at.isoformat() if update.started_at else None,
            update.finished_at.isoformat() if update.finished_at else None,
            error_json,
            run_id,
            expected_status.value,
        ),
    )
    return cursor.rowcount > 0


def delete_run(conn: sqlite3.Connection, run_id: RunId) -> None:
    in_tx = conn.in_transaction
    if not in_tx:
        conn.execute("BEGIN IMMEDIATE;")
    try:
        conn.execute("DELETE FROM node_executions WHERE run_id = ?;", (run_id,))
        conn.execute("DELETE FROM runs WHERE run_id = ?;", (run_id,))
        conn.execute("DELETE FROM events WHERE run_id = ?;", (run_id,))
        if not in_tx:
            conn.execute("COMMIT;")
    except BaseException:
        if not in_tx:
            conn.execute("ROLLBACK;")
        raise


def list_runs_by_status(
    conn: sqlite3.Connection,
    statuses: Sequence[RunStatus],
) -> list[Run]:
    if not statuses:
        return []
    placeholders = ",".join("?" for _ in statuses)
    cursor = conn.execute(
        f"""
        SELECT run_id, pipeline_id, spec_hash, status, input, workspace, pinned, created_at, started_at, finished_at, error
        FROM runs
        WHERE status IN ({placeholders})
        ORDER BY created_at ASC;
        """,
        [s.value for s in statuses],
    )
    return [_row_to_run(row) for row in cursor.fetchall()]


def list_all_runs(
    conn: sqlite3.Connection,
    statuses: Sequence[RunStatus] | None = None,
    limit: int = 100,
) -> list[Run]:
    if statuses:
        placeholders = ",".join("?" for _ in statuses)
        cursor = conn.execute(
            f"""
            SELECT run_id, pipeline_id, spec_hash, status, input, workspace, pinned, created_at, started_at, finished_at, error
            FROM runs
            WHERE status IN ({placeholders})
            ORDER BY created_at DESC
            LIMIT ?;
            """,
            [*[s.value for s in statuses], limit],
        )
    else:
        cursor = conn.execute(
            """
            SELECT run_id, pipeline_id, spec_hash, status, input, workspace, pinned, created_at, started_at, finished_at, error
            FROM runs
            ORDER BY created_at DESC
            LIMIT ?;
            """,
            (limit,),
        )
    return [_row_to_run(row) for row in cursor.fetchall()]


def get_spec_snapshot(conn: sqlite3.Connection, spec_hash: str) -> str | None:
    cursor = conn.execute(
        "SELECT spec_json FROM spec_snapshots WHERE spec_hash = ?;",
        (spec_hash,),
    )
    row = cursor.fetchone()
    return row[0] if row else None


def get_schemas_snapshot(conn: sqlite3.Connection, spec_hash: str) -> dict[str, dict[str, Any]]:
    cursor = conn.execute(
        "SELECT schemas_json FROM spec_snapshots WHERE spec_hash = ?;",
        (spec_hash,),
    )
    row = cursor.fetchone()
    if not row or not row[0]:
        return {}
    data = json.loads(row[0])
    return data if isinstance(data, dict) else {}


def update_spec_snapshot_json(conn: sqlite3.Connection, spec_hash: str, spec_json: str) -> None:
    conn.execute(
        "UPDATE spec_snapshots SET spec_json = ? WHERE spec_hash = ?;",
        (spec_json, spec_hash),
    )


def reset_run_for_retry(conn: sqlite3.Connection, run_id: RunId) -> int:
    resettable = ("failed", "cancelled", "indeterminate", "running", "waiting_for_approval")
    placeholders = ",".join("?" for _ in resettable)
    cur = conn.execute(
        f"""
        SELECT node_id, iteration FROM node_executions
        WHERE run_id = ? AND status IN ({placeholders});
        """,
        (str(run_id), *resettable),
    )
    reset_targets = cur.fetchall()
    for node_id, iteration in reset_targets:
        try:
            conn.execute(
                "DELETE FROM harness_checkpoints WHERE run_id = ? AND node_id = ? AND iteration = ?;",
                (str(run_id), str(node_id), int(iteration)),
            )
        except sqlite3.OperationalError:
            pass

    conn.execute(
        f"""
        UPDATE node_executions
        SET status = 'pending', finished_at = NULL, error = NULL, started_at = NULL
        WHERE run_id = ? AND status IN ({placeholders});
        """,
        (str(run_id), *resettable),
    )
    conn.execute(
        """
        UPDATE runs
        SET status = 'running', finished_at = NULL, error = NULL
        WHERE run_id = ?;
        """,
        (str(run_id),),
    )
    return len(reset_targets)