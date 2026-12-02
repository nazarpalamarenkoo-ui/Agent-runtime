import asyncio
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime:
        ...
        
class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)
    
class Sleeper(Protocol):
    async def sleep(self, seconds: float) -> None:
        ...


class SystemSleeper:
    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)