import asyncio
from pathlib import Path

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.runtime import Run
from agent_runtime.contracts.states import RunStatus
from agent_runtime.engine.engine import Engine
from agent_runtime.llm.contracts import LLMError, LLMRequest, LLMResponse
from agent_runtime.llm.recording import (
    RecordingLLMAdapter,
    ReplayExhausted,
    ReplayLLMAdapter,
    ReplayMismatch,
    ReplayUnconsumed,
)
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import events as event_repo
from tests.support.cassettes import use_cassette
from tests.support.fake_llm import DictSchemaResolver, FakeLLMAdapter
from tests.engine.test_engine_integration import SCHEMAS, make_pipeline


@pytest.mark.asyncio
async def test_record_and_replay_yields_identical_event_sequence(tmp_path: Path) -> None:
    cassette_file = tmp_path / "linear_run.jsonl"
    db_record = tmp_path / "db_record"
    db_replay = tmp_path / "db_replay"

    fake_llm = FakeLLMAdapter([{"summary": "Recorded and replayed successfully"}])

    async with open_storage(db_record, SystemClock()) as storage_rec:
        async with use_cassette(cassette_file, fake_llm, record=True) as adapter_rec:
            engine_rec = Engine(
                storage_rec,
                llm_adapter=adapter_rec,
                schema_resolver=DictSchemaResolver(SCHEMAS),
            )
            spec = make_pipeline()
            run_rec = await engine_rec.start_run(spec, {"text": "determinism test"})
            assert run_rec.status == RunStatus.succeeded

            events_rec = await storage_rec.read(
                lambda c: event_repo.events_after(c, run_rec.run_id)
            )

    async with open_storage(db_replay, SystemClock()) as storage_rep:
        async with use_cassette(cassette_file, record=False) as adapter_rep:
            engine_rep = Engine(
                storage_rep,
                llm_adapter=adapter_rep,
                schema_resolver=DictSchemaResolver(SCHEMAS),
            )
            spec = make_pipeline()
            run_rep = await engine_rep.start_run(spec, {"text": "determinism test"})
            assert run_rep.status == RunStatus.succeeded

            events_rep = await storage_rep.read(
                lambda c: event_repo.events_after(c, run_rep.run_id)
            )

    trace_rec = [(e.type, e.node_id, e.iteration, e.attempt, e.error_code, e.data) for e in events_rec]
    trace_rep = [(e.type, e.node_id, e.iteration, e.attempt, e.error_code, e.data) for e in events_rep]
    assert trace_rec == trace_rep


@pytest.mark.asyncio
async def test_replay_mismatch_shows_differing_field_and_context(tmp_path: Path) -> None:
    cassette_file = tmp_path / "mismatch.jsonl"
    fake_llm = FakeLLMAdapter([{"summary": "ok"}])

    async with use_cassette(cassette_file, fake_llm, record=True) as rec:
        await rec.generate(
            LLMRequest.from_prompt("original long prompt content 1234567890", model="gpt-4o", metadata={"node_id": "task"})
        )

    async with use_cassette(cassette_file, record=False, assert_consumed=False) as rep:
        with pytest.raises(ReplayMismatch) as exc_info:
            await rep.generate(
                LLMRequest.from_prompt("original long prompt CHANGED 1234567890", model="gpt-4o", metadata={"node_id": "task"})
            )

        msg = str(exc_info.value)
        assert "message" in msg or "content" in msg or "prompt" in msg
        assert "diff at" in msg or "length" in msg


@pytest.mark.asyncio
async def test_replay_error_with_retry_after_is_replayed_and_retried(tmp_path: Path) -> None:
    cassette_file = tmp_path / "error_retry.jsonl"
    db_dir = tmp_path / "db_retry"

    fake_llm = FakeLLMAdapter([
        LLMError(ErrorCode.llm_rate_limit, "Rate limited", retry_after=0.01),
        {"summary": "Success on retry"},
    ])

    async with use_cassette(cassette_file, fake_llm, record=True) as rec:
        async with open_storage(tmp_path / "rec_storage", SystemClock()) as st:
            eng = Engine(st, llm_adapter=rec, schema_resolver=DictSchemaResolver(SCHEMAS))
            run1 = await eng.start_run(make_pipeline(), {"text": "retry test"})
            assert run1.status == RunStatus.succeeded

    async with open_storage(db_dir, SystemClock()) as storage:
        async with use_cassette(cassette_file, record=False) as rep:
            engine = Engine(storage, llm_adapter=rep, schema_resolver=DictSchemaResolver(SCHEMAS))
            run2 = await engine.start_run(make_pipeline(), {"text": "retry test"})
            assert run2.status == RunStatus.succeeded


@pytest.mark.asyncio
async def test_replay_exhaustion_and_unconsumed_checks(tmp_path: Path) -> None:
    cassette_file = tmp_path / "drift.jsonl"
    fake_llm = FakeLLMAdapter([{"summary": "only one response"}])

    async with use_cassette(cassette_file, fake_llm, record=True) as rec:
        await rec.generate(LLMRequest.from_prompt("p1", model="gpt-4o", metadata={"node_id": "task"}))

    replay = ReplayLLMAdapter(cassette_file)
    await replay.generate(LLMRequest.from_prompt("p1", model="gpt-4o", metadata={"node_id": "task"}))
    with pytest.raises(ReplayExhausted, match="node 'task'"):
        await replay.generate(LLMRequest.from_prompt("p1", model="gpt-4o", metadata={"node_id": "task"}))

    replay_unused = ReplayLLMAdapter(cassette_file)
    with pytest.raises(ReplayUnconsumed, match="node 'task': 1"):
        replay_unused.assert_all_consumed()


@pytest.mark.asyncio
async def test_secrets_redacted_before_writing_to_disk(tmp_path: Path) -> None:
    cassette_file = tmp_path / "redacted.jsonl"
    fake_llm = FakeLLMAdapter([{"summary": "safe"}])
    secret = "sk-ant-api03-abcdef1234567890abcdef123456"

    async with use_cassette(cassette_file, fake_llm, record=True) as rec:
        await rec.generate(
            LLMRequest.from_prompt(f"Use key {secret} for request", model="gpt-4o", metadata={"node_id": "t1"})
        )

    content = cassette_file.read_text(encoding="utf-8")
    assert secret not in content
    assert "[REDACTED_API_KEY]" in content


@pytest.mark.asyncio
async def test_parallel_branches_replay_independence(tmp_path: Path) -> None:
    cassette_file = tmp_path / "parallel.jsonl"

    async with use_cassette(cassette_file, FakeLLMAdapter(), record=True) as rec:
        await rec.generate(LLMRequest.from_prompt("A", model="gpt-4o", metadata={"node_id": "branch_A"}))
        await rec.generate(LLMRequest.from_prompt("B", model="gpt-4o", metadata={"node_id": "branch_B"}))

    async with use_cassette(cassette_file, record=False) as rep:
        resp_b = await rep.generate(LLMRequest.from_prompt("B", model="gpt-4o", metadata={"node_id": "branch_B"}))
        resp_a = await rep.generate(LLMRequest.from_prompt("A", model="gpt-4o", metadata={"node_id": "branch_A"}))
        assert resp_b is not None
        assert resp_a is not None