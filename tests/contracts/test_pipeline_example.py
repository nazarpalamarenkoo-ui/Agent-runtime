from typing import Any

from agent_runtime.contracts.nodes import AgentNode, InputNode, OutputNode
from agent_runtime.contracts.pipeline import (
    PipelineSpec,
    canonical_json,
    compute_spec_hash,
)


def test_pipeline_example_loads(example_pipeline_data: dict[str, Any]) -> None:
    spec = PipelineSpec.model_validate(example_pipeline_data)

    assert spec.schema_version == 1
    assert spec.pipeline.id == "backend-review"
    assert spec.pipeline.name == "Backend Code Review"
    assert spec.pipeline.version == 1

    assert "default" in spec.llm_profiles
    profile = spec.llm_profiles["default"]
    assert profile.provider == "openrouter"
    assert profile.model == "provider-catalog-model-id"
    assert profile.credentials_ref == "openrouter-main"

    assert len(spec.agents) == 1
    agent = spec.agents[0]
    assert agent.id == "reviewer"
    assert agent.profile == "backend-developer"
    assert agent.llm_profile == "default"
    assert agent.skills == ("asp-net-core-rest-api-development",)
    assert len(agent.allowed_tools) == 1
    assert agent.allowed_tools[0].tool == "sql-mcp"
    assert agent.allowed_tools[0].operations == ("query",)
    assert spec.effective_llm_profile_id(agent) == "default"

    assert len(spec.nodes) == 3
    input_node, review_node, output_node = spec.nodes

    assert isinstance(input_node, InputNode)
    assert input_node.id == "input"

    assert isinstance(review_node, AgentNode)
    assert review_node.id == "review"
    assert review_node.agent_id == "reviewer"
    assert review_node.output_schema.ref == "schemas/review_result.v1.json"
    assert review_node.config.max_iterations == 8
    assert review_node.config.timeout_seconds == 180.0

    assert isinstance(output_node, OutputNode)
    assert output_node.id == "output"

    assert len(spec.edges) == 2
    edge1, edge2 = spec.edges

    assert edge1.from_ == "input"
    assert edge1.to == "review"
    assert len(edge1.input_mapping) == 1
    assert edge1.input_mapping[0].to == "task"

    assert edge2.from_ == "review"
    assert edge2.to == "output"
    assert len(edge2.input_mapping) == 1
    assert edge2.input_mapping[0].to == "result"


def test_pipeline_example_canonical_json_and_hash(example_pipeline_data: dict[str, Any]) -> None:
    spec = PipelineSpec.model_validate(example_pipeline_data)

    raw_json = canonical_json(spec)

    assert '"$ref":"schemas/review_result.v1.json"' in raw_json
    assert '"from":"input"' in raw_json
    assert '"from":"review"' in raw_json
    assert ": " not in raw_json
    assert ", " not in raw_json

    spec_hash = compute_spec_hash(raw_json)
    assert len(spec_hash) == 64
    assert spec_hash == compute_spec_hash(raw_json)

    roundtrip_spec = PipelineSpec.model_validate_json(raw_json)
    assert canonical_json(roundtrip_spec) == raw_json