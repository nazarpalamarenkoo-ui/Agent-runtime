import json
from collections.abc import Iterator
from typing import Final, Self

from pydantic import Field, field_validator, model_validator

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.base import (
    JsonData,
    Sha256Hex,
    SpecId,
    StrictInt,
    StrictModel,
    UtcDatetime,
)
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.states import (
    NodeStatus,
    RunStatus,
    is_terminal_node_status,
    is_terminal_run_status,
)
from agent_runtime.contracts.tool_calls import ToolCallRecord

MAX_RUN_INPUT_BYTES: Final[int] = 64 * 1024
MAX_NODE_OUTPUT_BYTES: Final[int] = 64 * 1024


class NodeKey(StrictModel):
    run_id: RunId
    node_id: SpecId
    iteration: StrictInt = Field(ge=1)

    def __iter__(self) -> Iterator[object]:  # type: ignore[override]
        return iter((self.run_id, self.node_id, self.iteration))

    def __hash__(self) -> int:
        return hash((self.run_id, self.node_id, self.iteration))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, NodeKey):
            return (self.run_id, self.node_id, self.iteration) == (other.run_id, other.node_id, other.iteration)
        return False

    @classmethod
    def of(cls, run_id: RunId, node_id: SpecId, iteration: int) -> Self:
        return cls(run_id=run_id, node_id=node_id, iteration=iteration)


class Run(StrictModel):

    run_id: RunId
    pipeline_id: SpecId
    spec_hash: Sha256Hex
    status: RunStatus
    input: JsonData = Field(default_factory=dict)
    workspace: str | None = Field(default=None)
    pinned: bool = Field(default=False)
    created_at: UtcDatetime
    started_at: UtcDatetime | None = Field(default=None)
    finished_at: UtcDatetime | None = Field(default=None)
    error: StructuredError | None = Field(default=None)

    @field_validator("input", mode="after")
    @classmethod
    def _validate_input_size(cls, v: JsonData) -> JsonData:
        if v is not None:
            raw = json.dumps(v, ensure_ascii=False)
            size_bytes = len(raw.encode("utf-8"))
            if size_bytes > MAX_RUN_INPUT_BYTES:
                raise ValueError(
                    f"Run input serialized size ({size_bytes} bytes) exceeds the inline limit "
                    f"of {MAX_RUN_INPUT_BYTES} bytes; larger inputs must be stored as an artifact"
                )
        return v

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        terminal = is_terminal_run_status(self.status)
        if terminal and self.finished_at is None:
            raise ValueError(f"Run with terminal status '{self.status.value}' must have finished_at set")
        if not terminal and self.finished_at is not None:
            raise ValueError(f"Run with non-terminal status '{self.status.value}' must not have finished_at")

        if self.status == RunStatus.created and self.started_at is not None:
            raise ValueError("Run in 'created' status must not have started_at set")

        if self.status == RunStatus.failed and self.error is None:
            raise ValueError("Run with status 'failed' must have an error set")
        if self.status == RunStatus.succeeded and self.error is not None:
            raise ValueError("Run with status 'succeeded' cannot have an error")

        if self.started_at is not None and self.started_at < self.created_at:
            raise ValueError(
                f"started_at ({self.started_at}) cannot be earlier than created_at ({self.created_at})"
            )
        if self.started_at is not None and self.finished_at is not None:
            if self.finished_at < self.started_at:
                raise ValueError(
                    f"finished_at ({self.finished_at}) cannot be earlier than started_at ({self.started_at})"
                )

        return self


class NodeExecution(StrictModel):

    key: NodeKey
    status: NodeStatus
    attempt: StrictInt = Field(default=1, ge=1)
    started_at: UtcDatetime | None = Field(default=None)
    finished_at: UtcDatetime | None = Field(default=None)
    retry_at: UtcDatetime | None = Field(default=None)
    output: JsonData = Field(default=None)
    output_artifact: ArtifactId | None = Field(default=None)
    error: StructuredError | None = Field(default=None)

    @field_validator("output", mode="after")
    @classmethod
    def _validate_output_size(cls, v: JsonData) -> JsonData:
        if v is not None:
            raw = json.dumps(v, ensure_ascii=False)
            size_bytes = len(raw.encode("utf-8"))
            if size_bytes > MAX_NODE_OUTPUT_BYTES:
                raise ValueError(
                    f"Node output serialized size ({size_bytes} bytes) exceeds the inline limit "
                    f"of {MAX_NODE_OUTPUT_BYTES} bytes; large outputs must be stored via 'output_artifact'"
                )
        return v

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.status == NodeStatus.retry_wait:
            if self.retry_at is None:
                raise ValueError("NodeExecution in 'retry_wait' status must have retry_at set")
        else:
            if self.retry_at is not None:
                raise ValueError(f"retry_at must be None when status is '{self.status.value}'")

        if self.output is not None and self.output_artifact is not None:
            raise ValueError("output and output_artifact are mutually exclusive; both cannot be set")

        if is_terminal_node_status(self.status):
            if self.finished_at is None:
                raise ValueError(
                    f"NodeExecution with terminal status '{self.status.value}' must have finished_at set"
                )

        if self.status == NodeStatus.failed and self.error is None:
            raise ValueError("NodeExecution with status 'failed' must have an error set")
        if self.status == NodeStatus.succeeded and self.error is not None:
            raise ValueError("NodeExecution with status 'succeeded' cannot have an error")

        if self.started_at is not None and self.finished_at is not None:
            if self.finished_at < self.started_at:
                raise ValueError(
                    f"finished_at ({self.finished_at}) cannot be earlier than started_at ({self.started_at})"
                )

        return self


class RunDetail(StrictModel):
    run: Run
    nodes: tuple[NodeExecution, ...] = ()
    open_intents: tuple[ToolCallRecord, ...] = ()
    pending_approvals: tuple[dict[str, JsonData], ...] = ()
    error: StructuredError | None = None