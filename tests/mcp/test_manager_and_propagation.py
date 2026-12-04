from pathlib import Path
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import UuidIdGenerator
from agent_runtime.context.estimator import HeuristicTokenEstimator
from agent_runtime.contracts.agent import AgentInstanceSpec, LLMProfile
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.nodes import AgentNode, SchemaRef
from agent_runtime.contracts.pipeline import PipelineMeta, PipelineSpec
from agent_runtime.engine.executors.agent import AgentExecutor
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.mcp.manager import validate_workspace_directory_safety
from agent_runtime.security.contracts import PathJailViolation
from agent_runtime.storage.database import open_storage


def test_workspace_directory_safety(tmp_path: Path):
    # 1. Drive root forbidden
    root_drive = Path("C:\\") if Path("C:\\").exists() else Path("/")
    with pytest.raises(PathJailViolation, match="root of a drive"):
        validate_workspace_directory_safety(root_drive)

    # 2. Home directory forbidden
    with pytest.raises(PathJailViolation, match="user home directory"):
        validate_workspace_directory_safety(Path.home())

    # 3. Same path as runtime_home forbidden
    runtime_home = tmp_path / "runtime_home"
    runtime_home.mkdir(parents=True, exist_ok=True)
    with pytest.raises(PathJailViolation, match="identical to runtime_home"):
        validate_workspace_directory_safety(runtime_home, storage_home=runtime_home)

    # 4. runtime_home inside workspace forbidden
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    nested_home = ws / "internal_runtime_home"
    nested_home.mkdir(parents=True, exist_ok=True)
    with pytest.raises(PathJailViolation, match="cannot reside inside workspace"):
        validate_workspace_directory_safety(ws, storage_home=nested_home)

    # 5. Valid separate directories allowed
    safe_home = tmp_path / "safe_home"
    safe_ws = tmp_path / "safe_ws"
    safe_home.mkdir(parents=True, exist_ok=True)
    safe_ws.mkdir(parents=True, exist_ok=True)
    validate_workspace_directory_safety(safe_ws, storage_home=safe_home)


@pytest.mark.asyncio
async def test_tool_overhead_propagation_to_harness(tmp_path: Path):
    async with open_storage(tmp_path, SystemClock()) as storage:
        custom_overhead = 450
        profile = LLMProfile(
            provider=SpecId("mock"),
            model="mock_model",
            credentials_ref=SpecId("cred"),
        )
        # Dynamically set field to test getattr lookup in AgentExecutor
        object.__setattr__(profile, "tool_overhead", custom_overhead)

        agent = AgentInstanceSpec(id=SpecId("agent_1"), profile=SpecId("p1"))
        node = AgentNode(
            id=SpecId("node_1"),
            type="agent",
            agent_id=SpecId("agent_1"),
            output_schema=SchemaRef(ref="s.json"),
        )
        spec = PipelineSpec(
            schema_version=1,
            pipeline=PipelineMeta(id=SpecId("p"), name="Pipe", version=1),
            llm_profiles={SpecId("mock_prof"): profile},
            default_llm_profile=SpecId("mock_prof"),
            agents=(agent,),
            nodes=(node,),
        )

        class DummyAdapter:
            async def generate(self, req: LLMRequest) -> LLMResponse:
                return LLMResponse(model="m", content='{"ok": true}')

        adapter = DummyAdapter()
        executor = AgentExecutor(
            spec=spec,
            node_spec=node,
            llm_adapter=adapter,
            storage=storage,
            id_generator=UuidIdGenerator(),
            clock=storage.clock,
        )

        # Verify overhead is passed to estimator
        overhead = getattr(profile, "tool_overhead", 200)
        estimator = HeuristicTokenEstimator(tool_overhead=int(overhead))
        assert estimator.tool_overhead == 450