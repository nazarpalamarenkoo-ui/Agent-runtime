from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from agent_runtime.common.ids import CallId, PayloadId, RunId
from agent_runtime.contracts.errors import ErrorCode, create_structured_error
from agent_runtime.contracts.tool_calls import (
    ToolCallRecord,
    ToolCallStatus,
    ToolEffect,
)


def _now() -> datetime:
    return datetime.now(UTC)


def test_read_effect_tool_call() -> None:
    """Read tools do not log intent (section 21.4)."""
    now = _now()
    record = ToolCallRecord(
        call_id=CallId("call_read"),
        run_id=RunId("run_1"),
        node_id="search_node",
        iteration=1,
        attempt=1,
        tool="knowledge_tool",
        operation="query",
        effect=ToolEffect.read,
        status=ToolCallStatus.succeeded,
        intent_at=None,
        finished_at=now,
        args_payload_id=PayloadId("p_args"),
        result_payload_id=PayloadId("p_res"),
    )
    assert record.effect == ToolEffect.read
    assert record.intent_at is None
    assert record.status == ToolCallStatus.succeeded


def test_write_and_destructive_effect_requires_intent_at() -> None:
    """Write and destructive tools require intent_at."""
    now = _now()
    for effect in (ToolEffect.write, ToolEffect.destructive):
        # Missing intent_at must raise ValidationError
        with pytest.raises(ValidationError) as exc:
            ToolCallRecord(
                call_id=CallId("call_fail"),
                run_id=RunId("run_1"),
                node_id="agent_1",
                iteration=1,
                attempt=1,
                tool="database",
                operation="update",
                effect=effect,
                status=ToolCallStatus.succeeded,
                intent_at=None,
                finished_at=now,
            )
        assert f"intent_at is required for tool calls with '{effect.value}' effect" in str(exc.value)


def test_read_effect_cannot_have_intent_at_or_intent_status() -> None:
    """Read effect must not set intent_at and cannot be in 'intent' status."""
    now = _now()
    # 1. intent_at forbidden for read
    with pytest.raises(ValidationError) as exc:
        ToolCallRecord(
            call_id=CallId("c1"),
            run_id=RunId("run_1"),
            node_id="n1",
            iteration=1,
            attempt=1,
            tool="db",
            operation="select",
            effect=ToolEffect.read,
            status=ToolCallStatus.succeeded,
            intent_at=now,
            finished_at=now,
        )
    assert "intent_at must be None for 'read' effect" in str(exc.value)

    # 2. status=intent forbidden for read
    with pytest.raises(ValidationError) as exc:
        ToolCallRecord(
            call_id=CallId("c2"),
            run_id=RunId("run_1"),
            node_id="n1",
            iteration=1,
            attempt=1,
            tool="db",
            operation="select",
            effect=ToolEffect.read,
            status=ToolCallStatus.intent,
        )
    assert "cannot have 'intent' status" in str(exc.value)


def test_intent_must_have_no_finished_at() -> None:
    """Status 'intent' implies execution is not finished yet."""
    now = _now()
    with pytest.raises(ValidationError) as exc:
        ToolCallRecord(
            call_id=CallId("c3"),
            run_id=RunId("run_1"),
            node_id="n1",
            iteration=1,
            attempt=1,
            tool="fs",
            operation="write",
            effect=ToolEffect.write,
            status=ToolCallStatus.intent,
            intent_at=now,
            finished_at=now,
        )
    assert "must not have finished_at" in str(exc.value)


def test_terminal_statuses_require_finished_at() -> None:
    """Terminal statuses (succeeded, failed, abandoned) require finished_at."""
    now = _now()
    for term_status in (ToolCallStatus.succeeded, ToolCallStatus.failed, ToolCallStatus.abandoned):
        with pytest.raises(ValidationError) as exc:
            ToolCallRecord(
                call_id=CallId("c4"),
                run_id=RunId("run_1"),
                node_id="n1",
                iteration=1,
                attempt=1,
                tool="fs",
                operation="write",
                effect=ToolEffect.write,
                status=term_status,
                intent_at=now,
                finished_at=None,
            )
        assert "must have finished_at set" in str(exc.value)


def test_succeeded_cannot_have_error() -> None:
    """Status 'succeeded' cannot have an error attached."""
    now = _now()
    err = create_structured_error(ErrorCode.tool_failed, "Failed")
    with pytest.raises(ValidationError) as exc:
        ToolCallRecord(
            call_id=CallId("c5"),
            run_id=RunId("run_1"),
            node_id="n1",
            iteration=1,
            attempt=1,
            tool="fs",
            operation="write",
            effect=ToolEffect.write,
            status=ToolCallStatus.succeeded,
            intent_at=now,
            finished_at=now,
            error=err,
        )
    assert "cannot have an error" in str(exc.value)


def test_finished_at_cannot_be_earlier_than_intent_at() -> None:
    """Chronology check: finished_at cannot precede intent_at."""
    now = _now()
    with pytest.raises(ValidationError) as exc:
        ToolCallRecord(
            call_id=CallId("c6"),
            run_id=RunId("run_1"),
            node_id="n1",
            iteration=1,
            attempt=1,
            tool="fs",
            operation="write",
            effect=ToolEffect.write,
            status=ToolCallStatus.succeeded,
            intent_at=now,
            finished_at=now - timedelta(seconds=1),
        )
    assert "cannot be earlier than intent_at" in str(exc.value)