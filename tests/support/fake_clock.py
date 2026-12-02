from datetime import UTC, datetime, timedelta


class FakeClock:

    def __init__(self, initial_time: datetime | None = None) -> None:
        if initial_time is not None:
            if initial_time.tzinfo is None:
                raise ValueError("Timezone-aware datetime required")
            self._current_time = initial_time.astimezone(UTC)
        else:
            self._current_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._current_time

    def set_time(self, new_time: datetime) -> None:
        if new_time.tzinfo is None:
            raise ValueError("Timezone-aware datetime required")
        self._current_time = new_time.astimezone(UTC)

    def set(self, new_time: datetime) -> None:
        self.set_time(new_time)

    def advance(self, delta: timedelta | None = None, *, seconds: float = 0.0) -> datetime:
        if delta is not None:
            self._current_time += delta
        if seconds != 0.0:
            self._current_time += timedelta(seconds=seconds)
        return self._current_time