from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic import ValidationError

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.base import JsonData
from agent_runtime.contracts.runtime import (
    MAX_NODE_OUTPUT_BYTES,
    MAX_RUN_INPUT_BYTES,
    NodeExecution,
    NodeKey,
    Run,
)
from agent_runtime.contracts.states import NodeStatus, RunStatus


def _now() -> datetime:
    return datetime.now(UTC)


def _spec_hash() -> str:
    return "a" * 64


def test_node_key_immutability_and_hashing() -> None:
    """Verify NodeKey is immutable, hashable, and unpackable as a tuple."""
    key1 = NodeKey(run_id=RunId("run_1"), node_id="node_a", iteration=1)
    key2 = NodeKey.of(RunId("run_1"), "node_a", 1)
    key3 = NodeKey(run_id=RunId("run_1"), node_id="node_a", iteration=2)

    assert key1 == key2
    assert hash(key1) == hash(key2)
    assert key1 != key3

    # Works as dictionary key
    lookup = {key1: "state_data"}
    assert lookup[key2] == "state_data"

    # Tuple unpacking
    run_id, node_id, iteration = key1
    assert (run_id, node_id, iteration) == ("run_1", "node_a", 1)


def test_node_key_iteration_starts_from_one() -> None:
    """iteration must be >= 1."""
    with pytest.raises(ValidationError):
        NodeKey(run_id=RunId("run_1"), node_id="node_a", iteration=0)


def test_run_created_status_invariants() -> None:
    """Run in 'created' status must not have started_at or finished_at."""
    now = _now()
    run = Run(
        run_id=RunId("run_1"),
        pipeline_id="pipe_1",
        spec_hash=_spec_hash(),
        status=RunStatus.created,
        created_at=now,
    )
    assert run.started_at is None
    assert run.finished_at is None

    # Cannot have started_at when created
    with pytest.raises(ValidationError) as exc:
        Run(
            run_id=RunId("run_1"),
            pipeline_id="pipe_1",
            spec_hash=_spec_hash(),
            status=RunStatus.created,
            created_at=now,
            started_at=now,
        )
    assert "status must not have started_at set" in str(exc.value)


def test_run_terminal_status_finished_at_invariant() -> None:
    """Terminal status <=> finished_at is set."""
    now = _now()
    with pytest.raises(ValidationError) as exc:
        Run(
            run_id=RunId("run_1"),
            pipeline_id="pipe_1",
            spec_hash=_spec_hash(),
            status=RunStatus.succeeded,
            created_at=now,
            started_at=now,
            finished_at=None,
        )
    assert "must have finished_at set" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Run(
            run_id=RunId("run_1"),
            pipeline_id="pipe_1",
            spec_hash=_spec_hash(),
            status=RunStatus.running,
            created_at=now,
            started_at=now,
            finished_at=now,
        )
    assert "must not have finished_at" in str(exc.value)


def test_run_input_size_limit() -> None:
    """Inputs exceeding 64 KB must be stored as artifacts."""
    now = _now()
    oversized = cast(JsonData, {"query": "x" * (MAX_RUN_INPUT_BYTES + 10)})
    with pytest.raises(ValidationError) as exc:
        Run(
            run_id=RunId("run_1"),
            pipeline_id="pipe_1",
            spec_hash=_spec_hash(),
            status=RunStatus.created,
            input=oversized,
            created_at=now,
        )
    assert "exceeds the inline limit" in str(exc.value)


def test_node_execution_retry_at_invariant() -> None:
    """retry_at <=> status == retry_wait."""
    key = NodeKey.of(RunId("run_1"), "step_1", 1)
    now = _now()

    # retry_wait requires retry_at
    with pytest.raises(ValidationError) as exc:
        NodeExecution(
            key=key,
            status=NodeStatus.retry_wait,
            attempt=1,
            started_at=now,
            retry_at=None,
        )
    assert "must have retry_at set" in str(exc.value)

    # running forbids retry_at
    with pytest.raises(ValidationError) as exc:
        NodeExecution(
            key=key,
            status=NodeStatus.running,
            attempt=1,
            started_at=now,
            retry_at=now + timedelta(seconds=10),
        )
    assert "retry_at must be None" in str(exc.value)


def test_node_execution_output_mutually_exclusive() -> None:
    """output and output_artifact are mutually exclusive."""
    key = NodeKey.of(RunId("run_1"), "step_1", 1)
    now = _now()

    with pytest.raises(ValidationError) as exc:
        NodeExecution(
            key=key,
            status=NodeStatus.succeeded,
            attempt=1,
            started_at=now,
            finished_at=now,
            output=cast(JsonData, {"result": 1}),
            output_artifact=ArtifactId("art_1"),
        )
    assert "mutually exclusive" in str(exc.value)


def test_node_execution_resolve_completed_empty_output_allowed() -> None:
    """Verify that succeeded nodes are permitted to have empty output for resolve_completed."""
    key = NodeKey.of(RunId("run_1"), "step_1", 1)
    now = _now()

    node = NodeExecution(
        key=key,
        status=NodeStatus.succeeded,
        attempt=1,
        started_at=now,
        finished_at=now,
        output=None,
        output_artifact=None,
    )
    assert node.status == NodeStatus.succeeded
    assert node.output is None
    assert node.output_artifact is None


def test_node_execution_attempt_starts_from_one() -> None:
    """attempt must be >= 1."""
    key = NodeKey.of(RunId("run_1"), "step_1", 1)
    with pytest.raises(ValidationError):
        NodeExecution(
            key=key,
            status=NodeStatus.ready,
            attempt=0,
        )


def test_node_output_size_limit() -> None:
    key = NodeKey.of(RunId("run_1"), "step_1", 1)
    now = _now()
    oversized = cast(JsonData, {"data": "x" * (MAX_NODE_OUTPUT_BYTES + 10)})

    with pytest.raises(ValidationError) as exc:
        NodeExecution(
            key=key,
            status=NodeStatus.succeeded,
            attempt=1,
            started_at=now,
            finished_at=now,
            output=oversized,
        )
    assert "exceeds the inline limit" in str(exc.value)