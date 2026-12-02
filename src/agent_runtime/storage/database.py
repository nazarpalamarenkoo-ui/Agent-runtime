from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypeVar

from agent_runtime.common.clock import Clock
from agent_runtime.storage.migrations import migrate
from agent_runtime.storage.readers import ReaderPool
from agent_runtime.storage.writer import TransactionContext, WriterThread

T = TypeVar("T")


class Storage:

    def __init__(self, writer: WriterThread, readers: ReaderPool, clock: Clock) -> None:
        self._writer = writer
        self._readers = readers
        self._clock = clock

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def writer(self) -> WriterThread:
        return self._writer

    @property
    def readers(self) -> ReaderPool:
        return self._readers

    async def write(
        self,
        fn: Callable[[TransactionContext], T],
        timeout: float | None = None,
    ) -> T:
        return await self._writer.write(fn, timeout=timeout)

    async def read(self, fn: Callable) -> T:
        return await self._readers.read(fn)

    async def close(self) -> None:
        await self._readers.close()
        await self._writer.close()


@asynccontextmanager
async def open_storage(
    runtime_home: Path | str,
    clock: Clock,
    num_readers: int = 4,
    db_filename: str = "runtime.db",
) -> AsyncIterator[Storage]:
    home = Path(runtime_home)
    home.mkdir(parents=True, exist_ok=True)
    db_path = home / db_filename

    writer = WriterThread(db_path, clock)

    def _run_migrations(tx: TransactionContext) -> None:
        migrate(tx.conn)

    await writer.write(_run_migrations)

    readers = ReaderPool(db_path, num_readers=num_readers)
    storage = Storage(writer, readers, clock)
    try:
        yield storage
    finally:
        await storage.close()