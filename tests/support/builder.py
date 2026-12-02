from typing import Any

from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.nodes import InputNode, NodeSpec, OutputNode
from agent_runtime.contracts.pipeline import PipelineMeta, PipelineSpec


def make_meta_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "pipe-test",
        "name": "Test Pipeline",
        "version": 1,
    }
    base.update(overrides)
    return base


def make_node_dict(node_type: str = "input", node_id: str = "in", **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": node_id,
        "type": node_type,
    }
    base.update(overrides)
    return base


def make_edge_dict(from_node: str = "in", to_node: str = "out", **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "from": from_node,
        "to": to_node,
        "input_mapping": [],
    }
    base.update(overrides)
    return base


def make_pipeline_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": make_meta_dict(),
        "llm_profiles": {},
        "agents": [],
        "nodes": [
            make_node_dict(node_type="input", node_id="in"),
            make_node_dict(node_type="output", node_id="out"),
        ],
        "edges": [
            make_edge_dict(from_node="in", to_node="out"),
        ],
    }
    base.update(overrides)
    return base


class PipelineBuilder:
    def __init__(self) -> None:
        self._id = "pipe-test"
        self._name = "Minimal Test Pipeline"
        self._version = 1
        self._nodes: tuple[NodeSpec, ...] = (
            InputNode(id="in", type="input"),
            OutputNode(id="out", type="output"),
        )
        self._edges: tuple[EdgeSpec, ...] = (
            EdgeSpec.model_validate({"from": "in", "to": "out"}),
        )

    def with_id(self, pipeline_id: str) -> "PipelineBuilder":
        self._id = pipeline_id
        return self

    def with_nodes(self, *nodes: NodeSpec) -> "PipelineBuilder":
        self._nodes = nodes
        return self

    def with_edges(self, *edges: EdgeSpec) -> "PipelineBuilder":
        self._edges = edges
        return self

    def build(self) -> PipelineSpec:
        return PipelineSpec(
            schema_version=1,
            pipeline=PipelineMeta(
                id=self._id,
                name=self._name,
                version=self._version,
            ),
            nodes=self._nodes,
            edges=self._edges,
        )


def build_minimal_pipeline() -> PipelineSpec:
    return PipelineBuilder().build()