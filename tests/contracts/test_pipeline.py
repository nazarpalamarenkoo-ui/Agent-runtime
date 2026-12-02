import json
from typing import Any

from pydantic import ValidationError
import pytest

from agent_runtime.contracts.agent import AgentInstanceSpec
from agent_runtime.contracts.nodes import InputNode, OutputNode
from agent_runtime.contracts.pipeline import (
    PipelineMeta,
    PipelineSpec,
    canonical_json,
    compute_spec_hash,
)
from tests.support.builder import (
    make_edge_dict,
    make_node_dict,
    make_pipeline_dict,
)


def test_pipeline_spec_from_dict_and_aliases() -> None:
    data = make_pipeline_dict(
        edges=[
            {
                "from": "in",
                "to": "out",
                "input_mapping": [{"to": "target_param", "from": "run.input.source_val"}],
            }
        ]
    )

    spec = PipelineSpec.model_validate(data)
    assert spec.edges[0].from_ == "in"
    assert spec.edges[0].to == "out"
    assert spec.edges[0].input_mapping[0].to == "target_param"
    assert spec.edges[0].input_mapping[0].from_.kind.value == "run_input"

    dumped = spec.model_dump(mode="json", by_alias=True)
    assert dumped["edges"][0]["from"] == "in"
    assert dumped["edges"][0]["input_mapping"][0]["from"] == "run.input.source_val"


def test_pipeline_defaults_materialization() -> None:
    minimal_data: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": {"id": "p1", "name": "Pipe", "version": 1},
        "nodes": [{"id": "in", "type": "input"}, {"id": "out", "type": "output"}],
        "edges": [{"from": "in", "to": "out"}],
    }
    spec = PipelineSpec.model_validate(minimal_data)

    assert spec.llm_profiles == {}
    assert spec.agents == ()
    assert spec.default_llm_profile is None
    assert spec.edges[0].input_mapping == ()
    assert spec.edges[0].condition is None
    assert spec.edges[0].back_edge is None


def test_pipeline_meta_validation() -> None:
    meta = PipelineMeta(id="p1", name="  Trimmed Name  ", version=1)
    assert meta.name == "Trimmed Name"

    with pytest.raises(ValidationError):
        PipelineMeta(id="p1", name="   ", version=1)

    with pytest.raises(ValidationError):
        PipelineMeta(id="p1", name="Valid", version=0)


def test_pipeline_spec_structural_uniqueness() -> None:
    dict_dup_nodes = make_pipeline_dict(
        nodes=[
            make_node_dict(node_id="dup", node_type="input"),
            make_node_dict(node_id="dup", node_type="output"),
        ]
    )
    with pytest.raises(ValidationError, match="Duplicate node IDs found"):
        PipelineSpec.model_validate(dict_dup_nodes)

    dict_dup_agents = make_pipeline_dict(
        agents=[
            {"id": "agent-1", "profile": "dev"},
            {"id": "agent-1", "profile": "qa"},
        ]
    )
    with pytest.raises(ValidationError, match="Duplicate agent IDs found"):
        PipelineSpec.model_validate(dict_dup_agents)


def test_pipeline_size_limits() -> None:
    nodes_200 = [make_node_dict(node_id=f"node_{i}", node_type="input" if i == 0 else "output") for i in range(200)]
    valid_data = make_pipeline_dict(
        nodes=nodes_200,
        edges=[make_edge_dict(from_node="node_0", to_node="node_1")],
    )
    assert len(PipelineSpec.model_validate(valid_data).nodes) == 200

    nodes_201 = [make_node_dict(node_id=f"node_{i}", node_type="input" if i == 0 else "output") for i in range(201)]
    invalid_data = make_pipeline_dict(
        nodes=nodes_201,
        edges=[make_edge_dict(from_node="node_0", to_node="node_1")],
    )
    with pytest.raises(ValidationError):
        PipelineSpec.model_validate(invalid_data)


def test_canonical_json_and_edge_order_determinism() -> None:
    data1 = make_pipeline_dict(
        nodes=[
            make_node_dict(node_id="in", node_type="input"),
            make_node_dict(node_id="step1", node_type="agent", agent_id="a1", output_schema={"$ref": "schemas/out.json"}),
            make_node_dict(node_id="out", node_type="output"),
        ],
        agents=[{"id": "a1", "profile": "dev"}],
        edges=[
            make_edge_dict(from_node="in", to_node="step1"),
            make_edge_dict(from_node="step1", to_node="out"),
        ],
    )

    spec1 = PipelineSpec.model_validate(data1)
    json1 = canonical_json(spec1)
    hash1 = compute_spec_hash(json1)

    assert len(hash1) == 64
    assert ": " not in json1
    assert ", " not in json1

    parsed = json.loads(json1)
    assert list(parsed.keys()) == sorted(parsed.keys())