import asyncio
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

from agent_runtime.storage.connection import DEFAULT_BUSY_TIMEOUT_MS, connect_reader
from agent_runtime.storage.errors import StorageError

T = TypeVar("T")


class ReaderPool:
    def __init__(
        self,
        db_path: Path | str,
        num_readers: int = 4,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        self._db_path = Path(db_path)
        self._num_readers = num_readers
        self._busy_timeout_ms = busy_timeout_ms
        self._local = threading.local()
        self._closed = False
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()

        def _init_reader() -> None:
            conn = connect_reader(self._db_path, self._busy_timeout_ms)
            self._local.conn = conn
            with self._lock:
                self._connections.append(conn)

        self._executor = ThreadPoolExecutor(
            max_workers=num_readers,
            thread_name_prefix="ReaderPool",
            initializer=_init_reader,
        )

    async def read(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        if self._closed:
            raise StorageError("ReaderPool is closed")

        loop = asyncio.get_running_loop()

        def _job() -> T:
            conn: sqlite3.Connection = self._local.conn
            started_tx = False
            if not conn.in_transaction:
                conn.execute("BEGIN;")
                started_tx = True
            try:
                return fn(conn)
            finally:
                if started_tx and conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except Exception:
                        pass

        return await loop.run_in_executor(self._executor, _job)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()

        def _close_all() -> None:
            with self._lock:
                for conn in self._connections:
                    try:
                        conn.close()
                    except Exception:
                        pass
                self._connections.clear()

        await loop.run_in_executor(self._executor, _close_all)
        self._executor.shutdown(wait=True)