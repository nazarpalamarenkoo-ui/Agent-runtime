import asyncio
from pathlib import Path
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.engine.engine import Engine
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import nodes as nodes_repo
from agent_runtime.validation.schema_resolver import SnapshotSchemaResolver

PARALLEL_SCHEMAS = {
    "schemas/branch.json": {
        "type": "object",
        "properties": {
            "branch": {"type": "string"},
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["branch"],
    },
    "schemas/merged_all.json": {
        "type": "object",
        "properties": {
            "branch_a": {"type": "object"},
            "branch_b": {"type": "object"},
        },
        "required": ["branch_a", "branch_b"],
    },
    "schemas/merged_items.json": {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["items"],
    },
}


def _build_parallel_spec(
    strategy: str = "all",
    reducer: str | None = None,
    merge_schema: str = "schemas/merged_all.json",
) -> PipelineSpec:
    merge_node: dict = {
        "id": "join",
        "type": "merge",
        "strategy": strategy,
        "output_schema": {"$ref": merge_schema},
    }
    if reducer is not None:
        merge_node["reducer"] = reducer

    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "par_pipe", "name": "Parallel Merge Pipeline", "version": 1},
        "default_llm_profile": "def",
        "llm_profiles": {
            "def": {"provider": "mock", "model": "m1", "credentials_ref": "c1"}
        },
        "agents": [
            {"id": "ag_a", "profile": "worker_a"},
            {"id": "ag_b", "profile": "worker_b"},
        ],
        "nodes": [
            {"id": "inp", "type": "input"},
            {"id": "fork", "type": "parallel"},
            {
                "id": "branch_a",
                "type": "agent",
                "agent_id": "ag_a",
                "output_schema": {"$ref": "schemas/branch.json"},
            },
            {
                "id": "branch_b",
                "type": "agent",
                "agent_id": "ag_b",
                "output_schema": {"$ref": "schemas/branch.json"},
            },
            merge_node,
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "fork"},
            {"from": "fork", "to": "branch_a"},
            {"from": "fork", "to": "branch_b"},
            {"from": "branch_a", "to": "join"},
            {"from": "branch_b", "to": "join"},
            {"from": "join", "to": "out"},
        ],
    })


class ParallelBranchLLM:
    def __init__(self, slow_branch_b_delay: float = 0.0) -> None:
        self.slow_branch_b_delay = slow_branch_b_delay

    async def generate(self, request: LLMRequest) -> LLMResponse:
        node_id = request.metadata.get("node_id")
        if node_id == "branch_a":
            return LLMResponse(
                model=request.model,
                content='{"branch": "A", "items": ["hero", "features"]}',
            )
        if node_id == "branch_b":
            if self.slow_branch_b_delay > 0:
                await asyncio.sleep(self.slow_branch_b_delay)
            return LLMResponse(
                model=request.model,
                content='{"branch": "B", "items": ["contact", "footer"]}',
            )
        return LLMResponse(model=request.model, content="{}")


@pytest.mark.asyncio
async def test_parallel_merge_all_and_reducer_strategies(tmp_path: Path):
    resolver = SnapshotSchemaResolver(PARALLEL_SCHEMAS)
    llm = ParallelBranchLLM()

    # 1. Strategy: ALL
    async with open_storage(tmp_path / "db_all", SystemClock()) as storage:
        spec_all = _build_parallel_spec(strategy="all", merge_schema="schemas/merged_all.json")
        engine = Engine(storage, llm_adapter=llm, schema_resolver=resolver)
        r_all = await engine.start_run(spec_all, {"topic": "parallel test"})
        assert r_all.status == RunStatus.succeeded
        out_all = await engine.get_run_output(r_all.run_id)
        assert out_all == {
            "branch_a": {"branch": "A", "items": ["hero", "features"]},
            "branch_b": {"branch": "B", "items": ["contact", "footer"]},
        }

    # 2. Strategy: REDUCER (concat_lists)
    async with open_storage(tmp_path / "db_red", SystemClock()) as storage:
        spec_red = _build_parallel_spec(
            strategy="reducer",
            reducer="concat_lists",
            merge_schema="schemas/merged_items.json",
        )
        engine = Engine(storage, llm_adapter=llm, schema_resolver=resolver)
        r_red = await engine.start_run(spec_red, {"topic": "reducer test"})
        assert r_red.status == RunStatus.succeeded
        out_red = await engine.get_run_output(r_red.run_id)
        assert out_red["items"] == ["hero", "features", "contact", "footer"]


@pytest.mark.asyncio
async def test_parallel_merge_first_success_cancels_slower_branch(tmp_path: Path):
    resolver = SnapshotSchemaResolver(PARALLEL_SCHEMAS)
    llm = ParallelBranchLLM(slow_branch_b_delay=10.0)

    async with open_storage(tmp_path / "db_first", SystemClock()) as storage:
        spec_first = _build_parallel_spec(
            strategy="first_success",
            merge_schema="schemas/branch.json",
        )
        engine = Engine(storage, llm_adapter=llm, schema_resolver=resolver)
        run = await engine.start_run(spec_first, {"topic": "race"})

        assert run.status == RunStatus.succeeded
        out = await engine.get_run_output(run.run_id)
        assert out == {"branch": "A", "items": ["hero", "features"]}

        all_nodes = await storage.read(lambda conn: nodes_repo.list_nodes(conn, run.run_id))
        status_by_id = {n.key.node_id: n.status for n in all_nodes}
        assert status_by_id["branch_a"] == NodeStatus.succeeded
        assert status_by_id["join"] == NodeStatus.succeeded
        assert status_by_id["branch_b"] == NodeStatus.cancelled