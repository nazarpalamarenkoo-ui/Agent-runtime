import asyncio
import sys
from pathlib import Path

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.agent import AgentInstanceSpec, LLMProfile
from agent_runtime.contracts.edges import EdgeSpec, InputMapping
from agent_runtime.contracts.nodes import (
    AgentNode,
    AgentNodeConfig,
    InputNode,
    OutputNode,
    RetryPolicy,
    SchemaRef,
)
from agent_runtime.contracts.pipeline import PipelineMeta, PipelineSpec
from agent_runtime.engine.engine import Engine
from agent_runtime.storage.database import open_storage
from tests.support.fake_llm import DictSchemaResolver, FakeLLMAdapter

SCHEMA_REF = SchemaRef.model_validate({"$ref": "schemas/output.json"})
SCHEMAS = {
    "schemas/output.json": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    }
}


def make_spec() -> PipelineSpec:
    return PipelineSpec(
        schema_version=1,
        pipeline=PipelineMeta(id="crash_pipe", name="Crash Pipeline", version=1),
        default_llm_profile="openai_gpt4",
        llm_profiles={"openai_gpt4": LLMProfile(provider="openai", model="gpt-4o", credentials_ref="k")},
        agents=(AgentInstanceSpec(id="agent_1", profile="worker"),),
        nodes=(
            InputNode(id="inp", type="input"),
            AgentNode.model_validate({
                "id": "task",
                "type": "agent",
                "agent_id": "agent_1",
                "output_schema": {"$ref": "schemas/output.json"},
                "config": {"timeout_seconds": 3600.0},
                "retry": {"max_attempts": 3},
            }),
            OutputNode(id="out", type="output"),
        ),
        edges=(
            EdgeSpec.model_validate({
                "from": "inp",
                "to": "task",
                "input_mapping": [{"to": "query", "from": "run.input.text"}],
            }),
            EdgeSpec.model_validate({"from": "task", "to": "out"}),
        ),
    )


async def main(db_dir: Path, ready_file: Path) -> None:
    async with open_storage(db_dir, SystemClock()) as storage:
        fake_llm = FakeLLMAdapter()
        fake_llm.hang = True

        def _hook(req):
            ready_file.touch()

        fake_llm.before_generate_hook = _hook
        engine = Engine(storage, llm_adapter=fake_llm, schema_resolver=DictSchemaResolver(SCHEMAS))
        spec = make_spec()
        await engine.start_run(spec, {"text": "crash test"}, wait=True)


if __name__ == "__main__":
    db = Path(sys.argv[1])
    ready = Path(sys.argv[2])
    asyncio.run(main(db, ready))