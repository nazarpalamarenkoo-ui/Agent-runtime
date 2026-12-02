import sqlite3
from pathlib import Path
from typing import Final

from agent_runtime.storage.errors import DatabaseCorrupted

APPLICATION_ID: Final[int] = 0x4152554E
DEFAULT_BUSY_TIMEOUT_MS: Final[int] = 5000


def _apply_common_pragmas(conn: sqlite3.Connection, busy_timeout_ms: int) -> None:
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(f"PRAGMA busy_timeout = {busy_timeout_ms};")

    cursor = conn.execute("PRAGMA journal_mode = WAL;")
    row = cursor.fetchone()
    if not row or str(row[0]).lower() != "wal":
        raise DatabaseCorrupted(f"Failed to enable WAL mode, got: '{row[0] if row else None}'")

    cursor = conn.execute("PRAGMA application_id;")
    row = cursor.fetchone()
    app_id = row[0] if row else 0
    if app_id == 0:
        conn.execute(f"PRAGMA application_id = {APPLICATION_ID};")
    elif app_id != APPLICATION_ID:
        raise DatabaseCorrupted(
            f"Invalid application_id: expected {APPLICATION_ID:#x}, got {app_id:#x}"
        )


def connect_writer(
    db_path: Path | str,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(db_path),
        timeout=busy_timeout_ms / 1000.0,
        isolation_level=None,
        check_same_thread=False,
    )
    _apply_common_pragmas(conn, busy_timeout_ms)
    conn.execute("PRAGMA synchronous = FULL;")
    return conn


def connect_reader(
    db_path: Path | str,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(db_path),
        timeout=busy_timeout_ms / 1000.0,
        isolation_level=None,
        check_same_thread=False,
    )
    _apply_common_pragmas(conn, busy_timeout_ms)
    conn.execute("PRAGMA query_only = ON;")
    return conn