import asyncio
import sqlite3
import threading
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from agent_runtime.common.clock import Clock, SystemClock
from agent_runtime.storage.connection import DEFAULT_BUSY_TIMEOUT_MS, connect_writer
from agent_runtime.storage.errors import (
    NestedTransactionError,
    StorageError,
    WriterBusy,
)

T = TypeVar("T")

_IN_TRANSACTION: ContextVar[bool] = ContextVar("in_transaction", default=False)


@dataclass(frozen=True, slots=True)
class TransactionContext:
    conn: sqlite3.Connection
    now: datetime


class WriterThread:
    """Dedicated single-thread worker for all SQLite mutations (Option B)."""

    def __init__(
        self,
        db_path_or_conn: Path | str | sqlite3.Connection,
        clock: Clock | None = None,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        self._clock = clock or SystemClock()
        self._busy_timeout_ms = busy_timeout_ms
        self._closed = False
        self._async_lock = asyncio.Lock()

        if isinstance(db_path_or_conn, sqlite3.Connection):
            self._conn: sqlite3.Connection | None = db_path_or_conn
            self._db_path: Path | None = None
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="WriterThread")
        else:
            db_path = Path(db_path_or_conn)
            self._db_path = db_path
            self._conn = None

            def _init_thread() -> None:
                self._conn = connect_writer(db_path, self._busy_timeout_ms)

            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="WriterThread",
                initializer=_init_thread,
            )
            
    async def write(
        self,
        fn: Callable[[TransactionContext], T],
        timeout: float | None = None,
    ) -> T:
        """Executes a synchronous mutation inside a BEGIN IMMEDIATE transaction."""
        if self._closed:
            raise StorageError("WriterThread is closed")

        loop = asyncio.get_running_loop()
        task_started = threading.Event()
        task_cancelled = threading.Event()

        def _job() -> T:
            if task_cancelled.is_set():
                raise asyncio.CancelledError()

            task_started.set()
            assert self._conn is not None

            now = self._clock.now()
            tx = TransactionContext(conn=self._conn, now=now)

            try:
                self._conn.execute("BEGIN IMMEDIATE;")
            except sqlite3.OperationalError as err:
                raise WriterBusy(f"Failed to acquire BEGIN IMMEDIATE lock: {err}") from err

            try:
                result = fn(tx)
                self._conn.execute("COMMIT;")
                return result
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise

        fut = loop.run_in_executor(self._executor, _job)

        try:
            if timeout is not None:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
            else:
                return await asyncio.shield(fut)
        except asyncio.CancelledError:
            if not task_started.is_set():
                task_cancelled.set()
            raise
        except TimeoutError as err:
            if not task_started.is_set():
                task_cancelled.set()
            raise WriterBusy(f"Writer queue wait timed out after {timeout}s") from err

    @asynccontextmanager
    async def transaction(self, timeout: float = 5.0) -> AsyncIterator[sqlite3.Connection]:
        """Backward-compatible transaction context manager."""
        if _IN_TRANSACTION.get():
            raise NestedTransactionError("Nested transactions are strictly forbidden in SingleWriter")

        try:
            await asyncio.wait_for(self._async_lock.acquire(), timeout=timeout)
        except TimeoutError as err:
            raise WriterBusy(f"Could not acquire writer lock within {timeout}s timeout") from err

        token = _IN_TRANSACTION.set(True)
        try:
            assert self._conn is not None
            self._conn.execute("BEGIN IMMEDIATE;")
            yield self._conn
            self._conn.execute("COMMIT;")
        except BaseException:
            if self._conn is not None:
                try:
                    self._conn.execute("ROLLBACK;")
                except Exception:
                    pass
            raise
        finally:
            _IN_TRANSACTION.reset(token)
            self._async_lock.release()

    async def close(self) -> None:
        """Closes the connection on the worker thread."""
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()

        def _close_job() -> None:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

        await loop.run_in_executor(self._executor, _close_job)
        self._executor.shutdown(wait=True)


SingleWriter = WriterThread