from collections.abc import Mapping
import json
import sqlite3
from typing import Any, cast

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.runtime import MAX_NODE_OUTPUT_BYTES, NodeExecution, NodeKey
from agent_runtime.contracts.states import NodeStatus
from agent_runtime.state_machine.planner import NodeUpdate


def _compact_oversized_output(parsed: Any, max_bytes: int = MAX_NODE_OUTPUT_BYTES - 1024) -> JsonData:
    if parsed is None:
        return None
    try:
        encoded = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        if len(encoded) <= max_bytes:
            return cast(JsonData, parsed)
    except Exception:
        pass

    if isinstance(parsed, Mapping):
        compact: dict[str, Any] = {}
        for k in (
            "status",
            "valid",
            "verdict",
            "selected_target",
            "forced_by_human",
            "human_retry",
            "next_iteration",
            "wave_iteration",
        ):
            if k in parsed:
                compact[k] = parsed[k]

        for k in ("summary", "feedback", "reasoning"):
            if k in parsed and parsed[k] is not None:
                compact[k] = str(parsed[k])[:2000]

        if isinstance(parsed.get("errors"), list):
            compact["errors"] = [str(e)[:400] for e in parsed["errors"][:10]]

        for k in ("created_files", "items", "required_files", "files"):
            if isinstance(parsed.get(k), list):
                compact[k] = [str(x)[:200] for x in parsed[k][:120]]

        compact["_truncated"] = True
        try:
            if len(json.dumps(compact, ensure_ascii=False).encode("utf-8")) <= max_bytes:
                return cast(JsonData, compact)
        except Exception:
            pass

        minimal: dict[str, Any] = {
            "status": str(parsed.get("status", "completed"))[:100],
            "summary": str(parsed.get("summary", "Output truncated to fit 64KB limit"))[:1000],
            "_truncated": True,
        }
        if "valid" in parsed:
            minimal["valid"] = bool(parsed["valid"])
        if "verdict" in parsed:
            minimal["verdict"] = str(parsed["verdict"])[:32]
        return cast(JsonData, minimal)

    if isinstance(parsed, str):
        raw_b = parsed.encode("utf-8")
        return raw_b[: max_bytes - 32].decode("utf-8", errors="ignore") + "... [truncated]"

    return cast(JsonData, {"_truncated": True, "preview": str(parsed)[:2000]})


def _safe_load_output(raw_json: str | None) -> JsonData:
    if raw_json is None:
        return None
    parsed = json.loads(raw_json)
    if len(raw_json.encode("utf-8")) <= MAX_NODE_OUTPUT_BYTES:
        return cast(JsonData, parsed)
    return _compact_oversized_output(parsed)


def insert_node_execution(conn: sqlite3.Connection, node: NodeExecution) -> None:
    error_json = json.dumps(node.error.model_dump(mode="json")) if node.error else None
    output_json = json.dumps(node.output) if node.output is not None else None

    conn.execute(
        """
        INSERT INTO node_executions (run_id, node_id, iteration, status, attempt, started_at, finished_at, retry_at, output, output_artifact, error)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            node.key.run_id,
            node.key.node_id,
            node.key.iteration,
            node.status.value,
            node.attempt,
            node.started_at.isoformat() if node.started_at else None,
            node.finished_at.isoformat() if node.finished_at else None,
            node.retry_at.isoformat() if node.retry_at else None,
            output_json,
            node.output_artifact,
            error_json,
        ),
    )


def get_node(conn: sqlite3.Connection, key: NodeKey) -> NodeExecution | None:
    cursor = conn.execute(
        """
        SELECT run_id, node_id, iteration, status, attempt, started_at, finished_at, retry_at, output, output_artifact, error
        FROM node_executions
        WHERE run_id = ? AND node_id = ? AND iteration = ?;
        """,
        (key.run_id, key.node_id, key.iteration),
    )
    row = cursor.fetchone()
    if not row:
        return None

    return NodeExecution(
        key=key,
        status=NodeStatus(row[3]),
        attempt=row[4],
        started_at=row[5],
        finished_at=row[6],
        retry_at=row[7],
        output=_safe_load_output(row[8]),
        output_artifact=ArtifactId(row[9]) if row[9] else None,
        error=StructuredError.model_validate(json.loads(row[10])) if row[10] else None,
    )


def list_nodes(conn: sqlite3.Connection, run_id: RunId) -> list[NodeExecution]:
    cursor = conn.execute(
        """
        SELECT run_id, node_id, iteration, status, attempt, started_at, finished_at, retry_at, output, output_artifact, error
        FROM node_executions
        WHERE run_id = ?
        ORDER BY node_id, iteration;
        """,
        (run_id,),
    )
    result: list[NodeExecution] = []
    for row in cursor.fetchall():
        result.append(
            NodeExecution(
                key=NodeKey.of(RunId(row[0]), row[1], row[2]),
                status=NodeStatus(row[3]),
                attempt=row[4],
                started_at=row[5],
                finished_at=row[6],
                retry_at=row[7],
                output=_safe_load_output(row[8]),
                output_artifact=ArtifactId(row[9]) if row[9] else None,
                error=StructuredError.model_validate(json.loads(row[10])) if row[10] else None,
            )
        )
    return result


def find_running_nodes(conn: sqlite3.Connection) -> list[NodeExecution]:
    cursor = conn.execute(
        """
        SELECT run_id, node_id, iteration, status, attempt, started_at, finished_at, retry_at, output, output_artifact, error
        FROM node_executions
        WHERE status = 'running';
        """
    )
    return [
        NodeExecution(
            key=NodeKey.of(RunId(r[0]), r[1], r[2]),
            status=NodeStatus.running,
            attempt=r[4],
            started_at=r[5],
            finished_at=r[6],
            retry_at=r[7],
            output=_safe_load_output(r[8]),
            output_artifact=ArtifactId(r[9]) if r[9] else None,
            error=StructuredError.model_validate(json.loads(r[10])) if r[10] else None,
        )
        for r in cursor.fetchall()
    ]


def find_nodes_for_recovery(conn: sqlite3.Connection) -> list[NodeExecution]:
    cursor = conn.execute(
        """
        SELECT run_id, node_id, iteration, status, attempt, started_at, finished_at, retry_at, output, output_artifact, error
        FROM node_executions
        WHERE status IN ('running', 'recovering')
        ORDER BY run_id, node_id, iteration;
        """
    )
    return [
        NodeExecution(
            key=NodeKey.of(RunId(r[0]), r[1], r[2]),
            status=NodeStatus(r[3]),
            attempt=r[4],
            started_at=r[5],
            finished_at=r[6],
            retry_at=r[7],
            output=_safe_load_output(r[8]),
            output_artifact=ArtifactId(r[9]) if r[9] else None,
            error=StructuredError.model_validate(json.loads(r[10])) if r[10] else None,
        )
        for r in cursor.fetchall()
    ]


def update_node_status(
    conn: sqlite3.Connection,
    key: NodeKey,
    expected_status: NodeStatus,
    expected_attempt: int,
    update: NodeUpdate,
) -> bool:
    error_json = json.dumps(update.error.model_dump(mode="json")) if update.error else None
    output_json = json.dumps(update.output) if update.output is not None else None

    cursor = conn.execute(
        """
        UPDATE node_executions
        SET status = ?, attempt = ?, started_at = coalesce(started_at, ?), finished_at = ?, retry_at = ?, output = ?, output_artifact = ?, error = ?
        WHERE run_id = ? AND node_id = ? AND iteration = ? AND status = ? AND attempt = ?;
        """,
        (
            update.status.value,
            update.attempt,
            update.started_at.isoformat() if update.started_at else None,
            update.finished_at.isoformat() if update.finished_at else None,
            update.retry_at.isoformat() if update.retry_at else None,
            output_json,
            update.output_artifact,
            error_json,
            key.run_id,
            key.node_id,
            key.iteration,
            expected_status.value,
            expected_attempt,
        ),
    )
    return cursor.rowcount > 0