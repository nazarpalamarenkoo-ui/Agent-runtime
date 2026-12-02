import uuid
from typing import NewType, Protocol

RunId = NewType("RunId", str)
ArtifactId = NewType("ArtifactId", str)
PayloadId = NewType("PayloadId", str)
CallId = NewType("CallId", str)


class IdGenerator(Protocol):
    def run_id(self) -> RunId:
        ...

    def artifact_id(self) -> ArtifactId:
        ...

    def payload_id(self) -> PayloadId:
        ...

    def call_id(self) -> CallId:
        ...


class UuidIdGenerator:
    def run_id(self) -> RunId:
        return RunId(f"run_{uuid.uuid4().hex}")

    def artifact_id(self) -> ArtifactId:
        return ArtifactId(f"artifact_{uuid.uuid4().hex}")

    def payload_id(self) -> PayloadId:
        return PayloadId(f"payload_{uuid.uuid4().hex}")

    def call_id(self) -> CallId:
        return CallId(f"call_{uuid.uuid4().hex}")


class DeterministicIdGenerator:

    def __init__(self, prefix: str = "test") -> None:
        self._prefix = prefix
        self._counter: dict[str, int] = {
            "run": 0,
            "artifact": 0,
            "payload": 0,
            "call": 0,
        }

    def _next(self, kind: str) -> str:
        self._counter[kind] += 1
        return f"{kind}_{self._prefix}_{self._counter[kind]}"

    def run_id(self) -> RunId:
        return RunId(self._next("run"))

    def artifact_id(self) -> ArtifactId:
        return ArtifactId(self._next("artifact"))

    def payload_id(self) -> PayloadId:
        return PayloadId(self._next("payload"))

    def call_id(self) -> CallId:
        return CallId(self._next("call"))