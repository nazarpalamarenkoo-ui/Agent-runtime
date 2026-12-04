import os
import sqlite3
import time
import psutil

from agent_runtime.common.ids import RunId
from agent_runtime.storage.database import Storage


async def register_mcp_process(
    storage: Storage,
    pid: int,
    create_time: float,
    slug: str,
    run_id: RunId,
) -> None:
    now_ts = time.time()

    def _insert(tx) -> None:
        tx.conn.execute(
            """
            INSERT INTO mcp_processes (pid, create_time, slug, run_id, started_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(pid, create_time) DO NOTHING;
            """,
            (pid, create_time, slug, str(run_id), now_ts),
        )

    await storage.write(_insert)


async def unregister_mcp_process(storage: Storage, pid: int, create_time: float) -> None:
    await storage.write(
        lambda tx: tx.conn.execute(
            "DELETE FROM mcp_processes WHERE pid = ? AND create_time = ?;",
            (pid, create_time),
        )
    )


async def cleanup_orphan_mcp_processes(storage: Storage) -> int:
    def _scan(conn: sqlite3.Connection) -> list[tuple[int, float, str]]:
        cursor = conn.execute("SELECT pid, create_time, slug FROM mcp_processes;")
        return cursor.fetchall()

    try:
        records = await storage.read(_scan)
    except sqlite3.OperationalError:
        return 0

    killed_count = 0

    for pid, expected_create_time, slug in records:
        try:
            parent = psutil.Process(pid)
            if abs(parent.create_time() - expected_create_time) < 1.0:
                cmdline_str = " ".join(parent.cmdline()).lower()
                if slug.lower() in cmdline_str or "python" in cmdline_str or "node" in cmdline_str:
                    descendants = parent.children(recursive=True)
                    for child in descendants:
                        try:
                            child.kill()
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass

                    parent.kill()
                    killed_count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    await storage.write(lambda tx: tx.conn.execute("DELETE FROM mcp_processes;"))
    return killed_count