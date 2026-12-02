from agent_runtime.common.ids import ArtifactId, IdGenerator, PayloadId, RunId


class SequentialIdGenerator:
    def __init__(self, prefix: str = "id") -> None:
        self._prefix = prefix
        self._counter = 0

    def next(self, prefix: str | None = None) -> str:
        self._counter += 1
        pfx = prefix or self._prefix
        return f"{pfx}-{self._counter}"

    def run_id(self) -> RunId:
        return RunId(self.next("run"))

    def artifact_id(self) -> ArtifactId:
        return ArtifactId(self.next("art"))

    def payload_id(self) -> PayloadId:
        return PayloadId(self.next("payload"))

    def __call__(self, prefix: str | None = None) -> str:
        return self.next(prefix)

    def reset(self) -> None:
        self._counter = 0