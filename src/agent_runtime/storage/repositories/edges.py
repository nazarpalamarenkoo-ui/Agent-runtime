import sqlite3

from agent_runtime.common.ids import RunId


def increment_edge_traversal(
    conn: sqlite3.Connection,
    run_id: RunId,
    edge_index: int,
) -> int:
    """Atomically increments the traversal counter for a given back-edge and returns the new count."""
    cursor = conn.execute(
        """
        INSERT INTO edge_traversals (run_id, edge_index, count)
        VALUES (?, ?, 1)
        ON CONFLICT(run_id, edge_index) DO UPDATE SET count = count + 1
        RETURNING count;
        """,
        (run_id, edge_index),
    )
    return cursor.fetchone()[0]


def get_edge_traversal(
    conn: sqlite3.Connection,
    run_id: RunId,
    edge_index: int,
) -> int:
    """Returns the current traversal count for an edge (0 if never traversed)."""
    cursor = conn.execute(
        "SELECT count FROM edge_traversals WHERE run_id = ? AND edge_index = ?;",
        (run_id, edge_index),
    )
    row = cursor.fetchone()
    return row[0] if row else 0


def list_edge_traversals(
    conn: sqlite3.Connection,
    run_id: RunId,
) -> dict[int, int]:
    """Returns all back-edge traversal counts for a run."""
    cursor = conn.execute(
        "SELECT edge_index, count FROM edge_traversals WHERE run_id = ?;",
        (run_id,),
    )
    return {row[0]: row[1] for row in cursor.fetchall()}