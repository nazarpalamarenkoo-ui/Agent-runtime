from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from agent_runtime.common.ids import PayloadId, RunId
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord


def test_payload_kind_excludes_node_output() -> None:
    """Ensure PayloadKind includes only ephemeral types and excludes node checkpoints."""
    kinds = {k.value for k in PayloadKind}
    assert kinds == {"llm_prompt", "llm_response", "tool_args", "tool_result"}
    assert "node_output" not in kinds


def test_payload_record_valid() -> None:
    """Verify successful instantiation of PayloadRecord."""
    now = datetime.now(UTC)
    payload = PayloadRecord(
        payload_id=PayloadId("p_1"),
        run_id=RunId("run_1"),
        kind=PayloadKind.llm_prompt,
        content={"prompt": "Translate this text"},
        created_at=now,
        expires_at=now + timedelta(days=7),
    )
    assert payload.kind == PayloadKind.llm_prompt
    assert payload.expires_at is not None and payload.expires_at > payload.created_at


def test_payload_record_expires_at_before_created_at_rejected() -> None:
    """Ensure expires_at cannot be earlier than created_at."""
    now = datetime.now(UTC)
    with pytest.raises(ValidationError) as exc:
        PayloadRecord(
            payload_id=PayloadId("p_1"),
            run_id=RunId("run_1"),
            kind=PayloadKind.tool_args,
            content={"arg": "value"},
            created_at=now,
            expires_at=now - timedelta(seconds=1),
        )
    assert "expires_at" in str(exc.value)