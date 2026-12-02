import json
import sqlite3

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.artifacts import ArtifactKind, ArtifactRecord


def insert_artifact(conn: sqlite3.Connection, record: ArtifactRecord) -> None:
    val_json = json.dumps(record.validation) if record.validation is not None else None
    conn.execute(
        """
        INSERT INTO artifacts (artifact_id, run_id, node_id, iteration, kind, schema_version, relative_path, size_bytes, sha256, created_at, validation)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            record.artifact_id,
            record.run_id,
            record.node_id,
            record.iteration,
            record.kind.value,
            record.schema_version,
            record.relative_path,
            record.size_bytes,
            record.sha256,
            record.created_at.isoformat(),
            val_json,
        ),
    )


def get_artifact(conn: sqlite3.Connection, artifact_id: ArtifactId) -> ArtifactRecord | None:
    cursor = conn.execute(
        """
        SELECT artifact_id, run_id, node_id, iteration, kind, schema_version, relative_path, size_bytes, sha256, created_at, validation
        FROM artifacts WHERE artifact_id = ?;
        """,
        (artifact_id,),
    )
    row = cursor.fetchone()
    if not row:
        return None

    return ArtifactRecord(
        artifact_id=ArtifactId(row[0]),
        run_id=RunId(row[1]),
        node_id=row[2],
        iteration=row[3],
        kind=ArtifactKind(row[4]),
        schema_version=row[5],
        relative_path=row[6],
        size_bytes=row[7],
        sha256=row[8],
        created_at=row[9],
        validation=json.loads(row[10]) if row[10] else None,
    )