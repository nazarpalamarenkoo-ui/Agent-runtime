from pydantic import TypeAdapter, ValidationError
import pytest

from agent_runtime.contracts.nodes import (
    AgentNode,
    AgentNodeConfig,
    ConditionNode,
    InputNode,
    MergeNode,
    MergeStrategy,
    NodeSpec,
    OutputNode,
    RetryPolicy,
    SchemaRef,
)


@pytest.mark.parametrize(
    "valid_path",
    [
        "schema.json",
        "schemas/agent_output.json",
        "v1/deep/nested/result.json",
    ],
)
def test_schema_ref_valid(valid_path: str) -> None:
    ref = SchemaRef(**{"$ref": valid_path})
    assert ref.ref == valid_path
    assert ref.model_dump() == {"$ref": valid_path}


@pytest.mark.parametrize(
    ("invalid_path", "match"),
    [
        ("schema.yaml", "must point to a '.json' file"),
        ("/schema.json", "cannot start with '/'"),
        ("C:/schema.json", "drive letters and URI schemes are forbidden"),
        ("schema.json#item", "URI fragments are not supported"),
        ("schemas//output.json", "empty segments or consecutive slashes"),
        ("./schema.json", "cannot contain '.' segments"),
        ("schemas/../schema.json", "parent directory traversal"),
        (".json", "filename cannot be empty"),
        ("a" * 257 + ".json", "String should have at most 256 characters"),
    ],
)
def test_schema_ref_invalid(invalid_path: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        SchemaRef(**{"$ref": invalid_path})


def test_agent_node_config_bounds() -> None:
    cfg = AgentNodeConfig()
    assert cfg.max_iterations == 30
    assert cfg.timeout_seconds == 300.0

    with pytest.raises(ValidationError):
        AgentNodeConfig(max_iterations=0)
    with pytest.raises(ValidationError):
        AgentNodeConfig(max_iterations=101)
    with pytest.raises(ValidationError):
        AgentNodeConfig(timeout_seconds=0.0) 


def test_retry_policy_invariants() -> None:
    rp = RetryPolicy()
    assert rp.delay_seconds == 1.0
    assert rp.max_delay_seconds == 60.0

    with pytest.raises(ValidationError, match="must be greater than or equal to"):
        RetryPolicy(delay_seconds=10.0, max_delay_seconds=5.0)


def test_merge_node_reducer_invariant() -> None:
    with pytest.raises(ValidationError, match="reducer is required when strategy is 'reducer'"):
        MergeNode(id="merge-1", type="merge", strategy=MergeStrategy.reducer)

    with pytest.raises(ValidationError, match="reducer must be None"):
        MergeNode(
            id="merge-1",
            type="merge",
            strategy=MergeStrategy.all,
            reducer="reducer-agent",
        )

    m = MergeNode(
        id="merge-1",
        type="merge",
        strategy=MergeStrategy.reducer,
        reducer="reducer-agent",
    )
    assert m.reducer == "reducer-agent"


def test_node_spec_discriminator_parsing() -> None:
    adapter = TypeAdapter(NodeSpec)

    n1 = adapter.validate_python({"id": "in", "type": "input"})
    assert isinstance(n1, InputNode)

    n2 = adapter.validate_python({
        "id": "agent",
        "type": "agent",
        "agent_id": "worker",
        "output_schema": {"$ref": "schema.json"},
    })
    assert isinstance(n2, AgentNode)

    with pytest.raises(ValidationError) as exc:
        adapter.validate_python({"id": "agent", "type": "agent"})
    assert any("agent_id" in err["loc"] for err in exc.value.errors())

    with pytest.raises(ValidationError):
        adapter.validate_python({"id": "custom", "type": "unknown_type"})