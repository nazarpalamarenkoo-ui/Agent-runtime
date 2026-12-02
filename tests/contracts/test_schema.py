from agent_runtime.contracts.pipeline import PipelineSpec


def test_pipeline_json_schema_contains_aliases_and_types() -> None:
    schema = PipelineSpec.model_json_schema()

    schema_str = str(schema)
    assert "'$ref'" in schema_str
    assert "'from'" in schema_str

    defs = schema.get("$defs", {})

    input_mapping_schema = defs.get("InputMapping", {})
    props = input_mapping_schema.get("properties", {})
    assert "from" in props
    assert "to" in props
    assert props["from"].get("type") == "string"

    edge_schema = defs.get("EdgeSpec", {})
    edge_props = edge_schema.get("properties", {})
    assert "from" in edge_props
    assert "to" in edge_props