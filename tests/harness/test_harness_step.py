import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import CallId, RunId, UuidIdGenerator
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.nodes import SchemaRef
from agent_runtime.contracts.runtime import NodeKey, Run
from agent_runtime.contracts.states import RunStatus
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.harness.contracts import HarnessConfig
from agent_runtime.harness.loop import AgentHarness
from agent_runtime.harness.tools import ToolDescriptor
from agent_runtime.llm.contracts import (
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.storage.database import Storage, open_storage
from agent_runtime.storage.repositories import runs, tool_calls as tool_calls_repo
from tests.support.cassettes import use_cassette
from tests.support.fake_llm import DictSchemaResolver, FakeLLMAdapter

NODE_KEY = NodeKey.of(RunId("run_harness_1"), "agent_node", 1)
SCHEMA_REF = SchemaRef.model_validate({"$ref": "schemas/output.json"})
SCHEMAS = {
    "schemas/output.json": {
        "type": "object",
        "properties": {"final_answer": {"type": "string"}},
        "required": ["final_answer"],
        "additionalProperties": False,
    }
}


async def init_test_run(storage: Storage, run_id: str = "run_harness_1") -> None:
    run = Run.model_validate({
        "run_id": RunId(run_id),
        "pipeline_id": "pipe_test",
        "spec_hash": "0" * 64,
        "status": RunStatus.running,
        "created_at": storage.clock.now(),
    })
    await storage.write(lambda tx: runs.insert_run(tx.conn, run, spec_json="{}"))


class MockToolExecutor:
    def __init__(self, responses: dict[str, Any] | None = None, delay: float = 0.0) -> None:
        self.responses = responses or {}
        self.delay = delay
        self.executed_calls: list[tuple[str, str, dict[str, Any]]] = []

    async def execute(
        self,
        call_id: CallId,
        tool: str,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> Any:
        self.executed_calls.append((tool, operation, dict(arguments)))
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        return self.responses.get(f"{tool}.{operation}", {"result": "mock_success"})


@pytest.mark.asyncio
async def test_tools_advertised_as_tool__operation_and_unallowed_hidden(tmp_path: Path) -> None:
    """Test 1: LLM only receives tool__operation for allowed operations; unallowed are hidden."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        captured_requests: list[LLMRequest] = []

        class InspectToolsLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                captured_requests.append(request)
                return LLMResponse(model="m", content='{"final_answer": "inspected"}')

        descriptors = {
            "db.select": ToolDescriptor(tool="db", operation="select", effect=ToolEffect.read),
            "db.delete": ToolDescriptor(tool="db", operation="delete", effect=ToolEffect.write),
            "fs.read": ToolDescriptor(tool="fs", operation="read", effect=ToolEffect.read),
        }
        allowed = (AllowedTool(tool="db", operations=("select",)),)

        harness = AgentHarness(
            llm_adapter=InspectToolsLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )

        res = await harness.run(
            key=NODE_KEY,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="run",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=MockToolExecutor(),
            output_schema=SCHEMA_REF,
        )
        assert res == {"final_answer": "inspected"}

        advertised = [t.name for t in captured_requests[0].tools]
        assert advertised == ["db__select"]
        assert "db__delete" not in advertised
        assert "fs__read" not in advertised


@pytest.mark.asyncio
async def test_last_step_tools_not_executed_pre_check(tmp_path: Path) -> None:
    """Test 3: If model requests tools on the very last step (max_steps), actions are NOT executed."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        tool_executor = MockToolExecutor()
        descriptors = {"calc.add": ToolDescriptor(tool="calc", operation="add", effect=ToolEffect.read)}
        allowed = (AllowedTool(tool="calc", operations=("add",)),)

        class ToolRequestingLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(
                    model="m",
                    tool_calls=(
                        ToolCallMessage(
                            id="c1",
                            type="function",
                            function=ToolCallFunction(name="calc__add", arguments={"x": 1}),
                        ),
                    ),
                )

        harness = AgentHarness(
            llm_adapter=ToolRequestingLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            config=HarnessConfig(max_steps=1),
        )

        with pytest.raises(NodeExecutionError) as exc:
            await harness.run(
                key=NODE_KEY,
                attempt=1,
                model="m",
                system_prompt="sys",
                user_prompt="start",
                allowed_tools=allowed,
                tool_descriptors=descriptors,
                tool_executor=tool_executor,
                output_schema=None,
            )

        assert exc.value.error.code == ErrorCode.max_iterations_exceeded
        assert len(tool_executor.executed_calls) == 0


@pytest.mark.asyncio
async def test_max_tool_calls_limit_exceeded(tmp_path: Path) -> None:
    """Test 4: Exceeding max_tool_calls stops with max_iterations_exceeded."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        descriptors = {"calc.add": ToolDescriptor(tool="calc", operation="add", effect=ToolEffect.read)}
        allowed = (AllowedTool(tool="calc", operations=("add",)),)

        class SpamToolsLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                calls = tuple(
                    ToolCallMessage(id=f"c_{i}", type="function", function=ToolCallFunction(name="calc__add", arguments={}))
                    for i in range(3)
                )
                return LLMResponse(model="m", tool_calls=calls)

        harness = AgentHarness(
            llm_adapter=SpamToolsLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            config=HarnessConfig(max_steps=5, max_tool_calls=2),
        )

        with pytest.raises(NodeExecutionError) as exc:
            await harness.run(
                key=NODE_KEY,
                attempt=1,
                model="m",
                system_prompt="sys",
                user_prompt="start",
                allowed_tools=allowed,
                tool_descriptors=descriptors,
                tool_executor=MockToolExecutor(),
                output_schema=None,
            )
        assert exc.value.error.code == ErrorCode.max_iterations_exceeded


@pytest.mark.asyncio
async def test_invalid_json_arguments_feedback_to_model(tmp_path: Path) -> None:
    """Test 5: Argument parse errors are returned as observation without crashing the node."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        descriptors = {"calc.add": ToolDescriptor(tool="calc", operation="add", effect=ToolEffect.read)}
        allowed = (AllowedTool(tool="calc", operations=("add",)),)
        recorded_requests: list[LLMRequest] = []

        class BadArgsLLM:
            step = 0

            async def generate(self, request: LLMRequest) -> LLMResponse:
                recorded_requests.append(request)
                self.step += 1
                if self.step == 1:
                    fn = ToolCallFunction(name="calc__add", arguments={}, parse_error="Unterminated string")
                    return LLMResponse(model="m", tool_calls=(ToolCallMessage(id="c1", type="function", function=fn),))
                return LLMResponse(model="m", content='{"final_answer": "fixed"}')

        harness = AgentHarness(
            llm_adapter=BadArgsLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )

        res = await harness.run(
            key=NODE_KEY,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="start",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=MockToolExecutor(),
            output_schema=SCHEMA_REF,
        )
        assert res == {"final_answer": "fixed"}

        step2_msgs = recorded_requests[1].messages
        assert any("InvalidArguments" in (m.content or "") for m in step2_msgs)


@pytest.mark.asyncio
async def test_missing_executor_returns_error_observation(tmp_path: Path) -> None:
    """Test 6: Missing tool executor returns structured error observation."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        descriptors = {"calc.add": ToolDescriptor(tool="calc", operation="add", effect=ToolEffect.read)}
        allowed = (AllowedTool(tool="calc", operations=("add",)),)

        class SingleToolLLM:
            step = 0

            async def generate(self, request: LLMRequest) -> LLMResponse:
                self.step += 1
                if self.step == 1:
                    return LLMResponse(
                        model="m",
                        tool_calls=(ToolCallMessage(id="c1", type="function", function=ToolCallFunction(name="calc__add", arguments={})),),
                    )
                return LLMResponse(model="m", content='{"final_answer": "recovered"}')

        harness = AgentHarness(
            llm_adapter=SingleToolLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )

        # tool_executor = None
        res = await harness.run(
            key=NODE_KEY,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="start",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=None,
            output_schema=SCHEMA_REF,
        )
        assert res == {"final_answer": "recovered"}


@pytest.mark.asyncio
async def test_arguments_schema_rejection_by_policy(tmp_path: Path) -> None:
    """Test 7: Arguments violating tool descriptor schema are rejected by policy."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        descriptors = {
            "calc.add": ToolDescriptor(
                tool="calc",
                operation="add",
                parameters_schema={"type": "object", "properties": {"val": {"type": "integer"}}, "required": ["val"]},
                effect=ToolEffect.read,
            )
        }
        allowed = (AllowedTool(tool="calc", operations=("add",)),)

        class SchemaViolatingLLM:
            step = 0

            async def generate(self, request: LLMRequest) -> LLMResponse:
                self.step += 1
                if self.step == 1:
                    return LLMResponse(
                        model="m",
                        tool_calls=(ToolCallMessage(id="c1", type="function", function=ToolCallFunction(name="calc__add", arguments={"val": "not_an_int"})),),
                    )
                return LLMResponse(model="m", content='{"final_answer": "handled"}')

        harness = AgentHarness(
            llm_adapter=SchemaViolatingLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )

        res = await harness.run(
            key=NODE_KEY,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="start",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=MockToolExecutor(),
            output_schema=SCHEMA_REF,
        )
        assert res == {"final_answer": "handled"}


@pytest.mark.asyncio
async def test_multiple_parallel_tool_calls_in_single_response(tmp_path: Path) -> None:
    """Test 8: Multiple tool calls in a single assistant response are executed sequentially."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)
        tool_executor = MockToolExecutor()
        descriptors = {
            "calc.add": ToolDescriptor(tool="calc", operation="add", effect=ToolEffect.read),
            "calc.sub": ToolDescriptor(tool="calc", operation="sub", effect=ToolEffect.read),
        }
        allowed = (AllowedTool(tool="calc", operations=("add", "sub")),)

        class MultiCallLLM:
            step = 0

            async def generate(self, request: LLMRequest) -> LLMResponse:
                self.step += 1
                if self.step == 1:
                    return LLMResponse(
                        model="m",
                        tool_calls=(
                            ToolCallMessage(id="c1", type="function", function=ToolCallFunction(name="calc__add", arguments={"a": 1})),
                            ToolCallMessage(id="c2", type="function", function=ToolCallFunction(name="calc__sub", arguments={"b": 2})),
                        ),
                    )
                return LLMResponse(model="m", content='{"final_answer": "both_done"}')

        harness = AgentHarness(
            llm_adapter=MultiCallLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )

        res = await harness.run(
            key=NODE_KEY,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="start",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=tool_executor,
            output_schema=SCHEMA_REF,
        )
        assert res == {"final_answer": "both_done"}
        assert len(tool_executor.executed_calls) == 2


@pytest.mark.asyncio
async def test_mutation_tool_timeout_preserves_intent_and_args_payload(tmp_path: Path) -> None:
    """Test 9: Mutation tool timeout leaves intent open with args payload; node becomes indeterminate."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)

        class HangingWriteToolExecutor:
            async def execute(
                self, call_id: CallId, tool: str, operation: str, arguments: Mapping[str, Any]
            ) -> Any:
                await asyncio.sleep(1.0)
                return {"written": True}

        descriptors = {"fs.write": ToolDescriptor(tool="fs", operation="write", effect=ToolEffect.write)}
        allowed = (AllowedTool(tool="fs", operations=("write",)),)

        class WriteLLM:
            async def generate(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(
                    model="m",
                    tool_calls=(ToolCallMessage(id="c_mut", type="function", function=ToolCallFunction(name="fs__write", arguments={"file": "a.txt"})),),
                )

        harness = AgentHarness(
            llm_adapter=WriteLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            config=HarnessConfig(max_steps=2, tool_timeout_seconds=0.05),
        )

        with pytest.raises(NodeExecutionError):
            await harness.run(
                key=NODE_KEY,
                attempt=1,
                model="m",
                system_prompt="sys",
                user_prompt="write",
                allowed_tools=allowed,
                tool_descriptors=descriptors,
                tool_executor=HangingWriteToolExecutor(),
                output_schema=None,
            )

        open_calls = await storage.read(lambda conn: tool_calls_repo.open_tool_calls_for_node(conn, NODE_KEY))
        assert len(open_calls) == 1
        assert open_calls[0].call_id == "c_mut"
        assert open_calls[0].args_payload_id is not None


@pytest.mark.asyncio
async def test_tool_timeout_and_large_result_truncation_with_history_check(tmp_path: Path) -> None:
    """Test 10: Model on step 3 observes [TRUNCATED] and timeout message in request.messages."""
    async with open_storage(tmp_path, SystemClock()) as storage:
        await init_test_run(storage)

        tool_executor = MockToolExecutor(
            responses={"data.fetch": {"huge_content": "A" * 100_000}}
        )
        descriptors = {
            "data.fetch": ToolDescriptor(tool="data", operation="fetch", effect=ToolEffect.read),
            "slow.wait": ToolDescriptor(tool="slow", operation="wait", effect=ToolEffect.read),
        }
        allowed = (
            AllowedTool(tool="data", operations=("fetch",)),
            AllowedTool(tool="slow", operations=("wait",)),
        )

        recorded_requests: list[LLMRequest] = []

        class MultiToolLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def generate(self, request: LLMRequest) -> LLMResponse:
                recorded_requests.append(request)
                self.calls += 1
                if self.calls == 1:
                    return LLMResponse(
                        model="m",
                        tool_calls=(ToolCallMessage(id="c_huge", type="function", function=ToolCallFunction(name="data__fetch", arguments={})),),
                    )
                elif self.calls == 2:
                    tool_executor.delay = 0.5
                    return LLMResponse(
                        model="m",
                        tool_calls=(ToolCallMessage(id="c_slow", type="function", function=ToolCallFunction(name="slow__wait", arguments={})),),
                    )
                else:
                    return LLMResponse(model="m", content='{"final_answer": "done"}')

        harness = AgentHarness(
            llm_adapter=MultiToolLLM(),
            storage=storage,
            id_generator=UuidIdGenerator(),
            config=HarnessConfig(max_steps=5, tool_timeout_seconds=0.1, max_observation_bytes=1000),
            schema_resolver=DictSchemaResolver(SCHEMAS),
        )

        res = await harness.run(
            key=NODE_KEY,
            attempt=1,
            model="m",
            system_prompt="sys",
            user_prompt="start",
            allowed_tools=allowed,
            tool_descriptors=descriptors,
            tool_executor=tool_executor,
            output_schema=SCHEMA_REF,
        )
        assert res == {"final_answer": "done"}

        step3_messages = recorded_requests[2].messages
        assert any("[TRUNCATED]" in (m.content or "") for m in step3_messages)
        assert any("timed out after" in (m.content or "") for m in step3_messages)


@pytest.mark.asyncio
async def test_harness_cassette_record_and_replay_multistep(tmp_path: Path) -> None:
    """Test 11: Multi-step tool cassette record and replay."""
    cassette_path = tmp_path / "harness_multistep.jsonl"
    descriptors = {"calc.add": ToolDescriptor(tool="calc", operation="add", effect=ToolEffect.read)}
    allowed = (AllowedTool(tool="calc", operations=("add",)),)
    tool_executor = MockToolExecutor(responses={"calc.add": {"sum": 42}})

    class ScriptedLLM:
        def __init__(self) -> None:
            self.step = 0

        async def generate(self, request: LLMRequest) -> LLMResponse:
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    model="m",
                    tool_calls=(ToolCallMessage(id="call_add", type="function", function=ToolCallFunction(name="calc__add", arguments={"a": 20, "b": 22})),),
                )
            return LLMResponse(model="m", content='{"final_answer": "42"}')

    # 1. Record
    async with open_storage(tmp_path / "db_rec", SystemClock()) as st_rec:
        await init_test_run(st_rec)
        async with use_cassette(cassette_path, ScriptedLLM(), record=True) as rec_adapter:
            harness = AgentHarness(
                llm_adapter=rec_adapter,
                storage=st_rec,
                id_generator=UuidIdGenerator(),
                schema_resolver=DictSchemaResolver(SCHEMAS),
            )
            out_rec = await harness.run(
                key=NODE_KEY,
                attempt=1,
                model="m",
                system_prompt="sys",
                user_prompt="add",
                allowed_tools=allowed,
                tool_descriptors=descriptors,
                tool_executor=tool_executor,
                output_schema=SCHEMA_REF,
            )
            assert out_rec == {"final_answer": "42"}

    # 2. Replay
    async with open_storage(tmp_path / "db_rep", SystemClock()) as st_rep:
        await init_test_run(st_rep)
        async with use_cassette(cassette_path, record=False) as rep_adapter:
            harness_rep = AgentHarness(
                llm_adapter=rep_adapter,
                storage=st_rep,
                id_generator=UuidIdGenerator(),
                schema_resolver=DictSchemaResolver(SCHEMAS),
            )
            out_rep = await harness_rep.run(
                key=NODE_KEY,
                attempt=1,
                model="m",
                system_prompt="sys",
                user_prompt="add",
                allowed_tools=allowed,
                tool_descriptors=descriptors,
                tool_executor=tool_executor,
                output_schema=SCHEMA_REF,
            )
            assert out_rep == {"final_answer": "42"}