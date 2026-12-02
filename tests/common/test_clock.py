from datetime import UTC, datetime, timedelta, timezone
import time

import pytest

from agent_runtime.common.clock import Clock, SystemClock
from tests.support.fake_clock import FakeClock


def test_system_clock_protocol_and_utc() -> None:
    clock: Clock = SystemClock()
    now1 = clock.now()

    assert isinstance(now1, datetime)
    assert now1.tzinfo is UTC
    assert now1.utcoffset() == timedelta(0)

    sys_now = datetime.now(UTC)
    assert abs((now1 - sys_now).total_seconds()) < 1.0

    time.sleep(0.001)
    now2 = clock.now()
    assert now2 >= now1


def test_fake_clock_operations() -> None:
    clock = FakeClock()
    _proto_clock: Clock = clock
    start = clock.now()
    assert start == datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    clock.advance(timedelta(minutes=5))
    assert clock.now() == datetime(2026, 1, 1, 12, 5, 0, tzinfo=UTC)

    clock.advance(seconds=30)
    assert clock.now() == datetime(2026, 1, 1, 12, 5, 30, tzinfo=UTC)

    plus_two = timezone(timedelta(hours=2))
    target_dt = datetime(2026, 5, 1, 10, 0, 0, tzinfo=plus_two)
    clock.set_time(target_dt)
    assert clock.now() == datetime(2026, 5, 1, 8, 0, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="Timezone-aware datetime required"):
        clock.set_time(datetime(2026, 1, 1, 12, 0, 0))

    with pytest.raises(ValueError, match="Timezone-aware datetime required"):
        FakeClock(initial_time=datetime(2026, 1, 1, 12, 0, 0))