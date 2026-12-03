from pathlib import Path
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import CallId, UuidIdGenerator
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.contracts import HarnessConfig
from agent_runtime.harness.loop import AgentHarness
from agent_runtime.harness.react import extract_json_payload, extract_thought
from agent_runtime.harness.tools import ToolDescriptor
from agent_runtime.llm.contracts import (
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import events as events_repo


def test_multimodel_json_and_thought_extractor():
    # 1. Qwen / DeepSeek <think> blocks + prose before JSON
    raw_qwen = (
        "<think>\nI need to plan 3 sections for the user.\n</think>\n"
        "Sure! Here is the JSON response matching your schema:\n"
        '{"status": "ok", "note": "braces {inside} string"}\n'
        "Let me know if you need anything else!"
    )
    assert extract_thought(raw_qwen) == "I need to plan 3 sections for the user."
    assert extract_json_payload(raw_qwen) == '{"status": "ok", "note": "braces {inside} string"}'

    # 2. GPT-OSS / ReAct Thought: prefix
    raw_gpt = (
        "Thought: I have inspected all files and everything is valid.\n"
        '{"verdict": "pass", "score": 98}'
    )
    assert extract_thought(raw_gpt) == "I have inspected all files and everything is valid."
    assert extract_json_payload(raw_gpt) == '{"verdict": "pass", "score": 98}'


class RepeatingToolLLM:

    def __init__(self) -> None:
        self.step = 0
        self.prompts_seen: list[str] = []

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self.step += 1
        self.prompts_seen.append(req.prompt)
        if self.step in (1, 2):
            return LLMResponse(
                model=req.model,
                content=f"<think>Step {self.step} thinking about reading same.txt</think>",
                tool_calls=(
                    ToolCallMessage(
                        id=f"call_{self.step}",
                        type="function",
                        function=ToolCallFunction(name="fs__read", arguments={"path": "same.txt"}),
                    ),
                ),
            )
        return LLMResponse(
            model=req.model,
            content="Here is the final answer:\n{\"result\": \"completed_after_guard\"}",
        )


class CountingReadExecutor:
    def __init__(self) -> None:
        self.calls_count = 0

    async def execute(self, call_id: CallId, tool: str, operation: str, arguments: dict) -> str:
        self.calls_count += 1
        return "FILE_CONTENT_OK"


@pytest.mark.asyncio
async def test_smart_harness_repetition_guard_and_state_summary(tmp_path: Path):
    async with open_storage(tmp_path, SystemClock()) as storage:
        run_id = "run_smart_7a"
        key = NodeKey(run_id=run_id, node_id=SpecId("smart_node"), iteration=1)

        def _seed(tx):
            now = tx.now.isoformat()
            h = "0" * 64
            tx.conn.execute(
                "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, ?, ?);",
                (h, "{}", now),
            )
            tx.conn.execute(
                "INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, created_at, started_at) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (run_id, "p1", h, "running", "{}", now, now),
            )

        await storage.write(_seed)

        llm = RepeatingToolLLM()
        executor = CountingReadExecutor()
        harness = AgentHarness(
            llm_adapter=llm,
            storage=storage,
            id_generator=UuidIdGenerator(),
            config=HarnessConfig(max_steps=5, detect_repetitions=True, include_action_ledger=True),
        )
        descriptors = {
            "fs.read": ToolDescriptor(
                tool=SpecId("fs"),
                operation="read",
                effect=ToolEffect.read,
                parameters_schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            )
        }

        out = await harness.run(
            key=key,
            attempt=1,
            model="openai/gpt-oss-120b",
            system_prompt="You are a smart agent.",
            user_prompt="Read same.txt and finish.",
            allowed_tools=(AllowedTool(tool=SpecId("fs"), operations=("read",)),),
            tool_descriptors=descriptors,
            tool_executor=executor,
            output_schema=None,
        )

        # 1. Final JSON parsed despite preamble "Here is the final answer:"
        assert out == {"result": "completed_after_guard"}

        # 2. Although model called fs__read('same.txt') twice, executor ran only once
        assert executor.calls_count == 1

        # 3. Steps 2 and 3 include [Node Execution State: Step 1: fs.read(path='same.txt') -> succeeded]
        assert "[Node Execution State: Step 1: fs.read(path='same.txt') -> succeeded]" in llm.prompts_seen[1]

        # 4. Extracted model thought is stored in llm.completed events
        evs = await storage.read(lambda conn: events_repo.events_after(conn, run_id))
        completed_evs = [e for e in evs if e.type.value == "llm.completed"]
        assert completed_evs[0].data["thought"] == "Step 1 thinking about reading same.txt"