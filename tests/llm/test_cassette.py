import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_runtime.common.redaction import redact_json_data
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.cassette import (
    CURRENT_CASSETTE_VERSION,
    CassetteCorrupted,
    CassetteData,
    CassetteEntry,
    CassetteHeader,
    CassetteVersionMismatch,
    ErrorOutcome,
    ResponseOutcome,
    compute_request_hash,
    load_cassette,
    normalize_request,
    save_cassette,
)
from agent_runtime.llm.contracts import LLMRequest


def test_request_normalization_redacts_and_strips_volatile() -> None:
    req = LLMRequest.from_prompt(
        prompt="Authorization: Bearer secret_jwt_12345",
        model="gpt-4o",
        system_prompt="My secret key is sk-ant-12345678901234567890",
        metadata={
            "run_id": "run_volatile_999",
            "call_id": "call_volatile_111",
            "node_id": "agent_worker",
            "attempt": 1,
            "api_key": "secret_token_12345",
        },
    )

    norm = normalize_request(req)

    # Volatile keys stripped
    assert "run_id" not in norm.metadata
    assert "call_id" not in norm.metadata

    # Deterministic metadata preserved
    assert norm.metadata["node_id"] == "agent_worker"
    assert norm.metadata["attempt"] == 1
    assert norm.metadata["api_key"] == "[REDACTED]"

    # Sensitive strings redacted
    assert "secret_jwt_12345" not in norm.prompt
    assert "[REDACTED]" in norm.prompt
    assert norm.system_prompt is not None
    assert "sk-ant-12345678901234567890" not in norm.system_prompt
    assert "[REDACTED_API_KEY]" in norm.system_prompt


def test_volatile_metadata_run_id_does_not_affect_hash() -> None:
    req1 = LLMRequest.from_prompt(
        prompt="hello",
        model="gpt-4o",
        metadata={"node_id": "n1", "attempt": 1, "run_id": "run_AAA"},
    )
    req2 = LLMRequest.from_prompt(
        prompt="hello",
        model="gpt-4o",
        metadata={"node_id": "n1", "attempt": 1, "run_id": "run_BBB"},
    )

    hash1 = compute_request_hash(normalize_request(req1))
    hash2 = compute_request_hash(normalize_request(req2))

    assert hash1 == hash2


def test_deterministic_metadata_attempt_changes_hash() -> None:
    req1 = LLMRequest.from_prompt(
        prompt="hello",
        model="gpt-4o",
        metadata={"node_id": "n1", "attempt": 1},
    )
    req2 = LLMRequest.from_prompt(
        prompt="hello",
        model="gpt-4o",
        metadata={"node_id": "n1", "attempt": 2},
    )

    hash1 = compute_request_hash(normalize_request(req1))
    hash2 = compute_request_hash(normalize_request(req2))

    assert hash1 != hash2


def test_cassette_save_and_load_roundtrip(tmp_path: Path) -> None:
    file_path = tmp_path / "test.jsonl"
    header = CassetteHeader.model_validate({
        "cassette_version": CURRENT_CASSETTE_VERSION,
        "created_at": datetime(2026, 1, 1, tzinfo=UTC),
        "adapter_name": "unit_test",
    })
    req = normalize_request(LLMRequest.from_prompt(prompt="test prompt", model="gpt-4o"))
    req_hash = compute_request_hash(req)

    entry1 = CassetteEntry.model_validate({
        "node_key": "agent_node",
        "request": req,
        "request_hash": req_hash,
        "outcome": {"type": "response", "content": '{"ok": true}', "model": "gpt-4o"},
    })
    entry2 = CassetteEntry.model_validate({
        "node_key": "agent_node",
        "request": req,
        "request_hash": req_hash,
        "outcome": {
            "type": "error",
            "code": ErrorCode.llm_rate_limit,
            "message": "429 Too Many Requests",
            "retry_after": 5.0,
        },
    })

    data = CassetteData(header=header, entries=(entry1, entry2))
    save_cassette(file_path, data)

    loaded = load_cassette(file_path)
    assert loaded.header.cassette_version == CURRENT_CASSETTE_VERSION
    assert loaded.header.adapter_name == "unit_test"
    assert len(loaded.entries) == 2
    assert loaded.entries[0].outcome.type == "response"
    assert loaded.entries[1].outcome.type == "error"
    assert loaded.entries[1].outcome.retry_after == 5.0


def test_cassette_unsupported_version_rejected(tmp_path: Path) -> None:
    file_path = tmp_path / "v999.jsonl"
    header = json.dumps({"cassette_version": 999, "created_at": "2026-01-01T00:00:00Z", "adapter_name": "x"})
    file_path.write_text(header + "\n", encoding="utf-8")

    with pytest.raises(CassetteVersionMismatch, match="Line 1"):
        load_cassette(file_path)


def test_cassette_roundtrip_with_unicode_line_separator(tmp_path: Path) -> None:
    file_path = tmp_path / "unicode.jsonl"
    header = CassetteHeader.model_validate({
        "cassette_version": CURRENT_CASSETTE_VERSION,
        "created_at": datetime(2026, 1, 1, tzinfo=UTC),
        "adapter_name": "unit_test",
    })
    prompt_with_sep = "Line1\u2028Line2 with web content\u2029Line3"
    req = normalize_request(LLMRequest.from_prompt(prompt=prompt_with_sep, model="gpt-4o"))
    entry = CassetteEntry.model_validate({
        "node_key": "n",
        "request": req,
        "request_hash": compute_request_hash(req),
        "outcome": {"type": "response", "content": '{"ok": true}', "model": "gpt-4o"},
    })

    save_cassette(file_path, CassetteData(header=header, entries=(entry,)))
    loaded = load_cassette(file_path)
    assert len(loaded.entries) == 1
    assert loaded.entries[0].request.prompt == prompt_with_sep