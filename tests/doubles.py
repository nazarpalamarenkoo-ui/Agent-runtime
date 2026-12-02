from datetime import UTC, datetime, timedelta
from typing import Any


class FakeClock:

    def __init__(self, initial_time: datetime | None = None) -> None:
        self._current_time = initial_time or datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._current_time

    def advance(self, seconds: float = 0.0, **kwargs: Any) -> datetime:
        self._current_time += timedelta(seconds=seconds, **kwargs)
        return self._current_time

    def set(self, new_time: datetime) -> None:
        if new_time.tzinfo is None:
            raise ValueError("Timezone-aware datetime required")
        self._current_time = new_time.astimezone(UTC)


class SequentialIdGenerator:

    def __init__(self, prefix: str = "id") -> None:
        self._prefix = prefix
        self._counter = 0

    def next(self, prefix: str | None = None) -> str:
        self._counter += 1
        pfx = prefix or self._prefix
        return f"{pfx}-{self._counter}"

    def __call__(self, prefix: str | None = None) -> str:
        return self.next(prefix)