import copy
from typing import Any

from agent_runtime.contracts.pipeline import PipelineSpec

WORK_SCHEMA_REF = "schemas/work.json"

OPEN_SCHEMA: dict[str, Any] = {"type": "object", "properties": {"title": {"type": "string"}}}
CLOSED_SCHEMA: dict[str, Any] = {**OPEN_SCHEMA, "additionalProperties": False}


def agent_node(node_id: str, agent_id: str = "a1", schema_ref: str = WORK_SCHEMA_REF) -> dict[str, Any]:
    return {"id": node_id, "type": "agent", "agent_id": agent_id, "output_schema": {"$ref": schema_ref}}


def edge(source: str, target: str, **extra: Any) -> dict[str, Any]:
    return {"from": source, "to": target, **extra}


def predicate(field: str = "run.input.x", op: str = "exists") -> dict[str, Any]:
    return {"field": field, "op": op}


def mapping(source: str, to: str = "x") -> list[dict[str, Any]]:
    return [{"to": to, "from": source}]


def valid_pipeline_dict() -> dict[str, Any]:
    """in -> work -> out. Valid, no warnings, with or without schemas."""
    return {
        "schema_version": 1,
        "pipeline": {"id": "p1", "name": "Test", "version": 1},
        "default_llm_profile": "main",
        "llm_profiles": {"main": {"provider": "openai", "model": "gpt-4o", "credentials_ref": "cred"}},
        "agents": [{"id": "a1", "profile": "writer"}],
        "nodes": [{"id": "in", "type": "input"}, agent_node("work"), {"id": "out", "type": "output"}],
        "edges": [edge("in", "work"), edge("work", "out")],
    }


def condition_pipeline_dict() -> dict[str, Any]:
    """in -> c(condition) -> work -> out, plus c -> out as the default branch."""
    data = valid_pipeline_dict()
    data["nodes"] = [{"id": "in", "type": "input"}, {"id": "c", "type": "condition"},
                     agent_node("work"), {"id": "out", "type": "output"}]
    data["edges"] = [edge("in", "c"), edge("c", "work", condition=predicate()),
                     edge("work", "out"), edge("c", "out", is_default=True)]
    return data


def loop_pipeline_dict(back_target: str = "work") -> dict[str, Any]:
    """in -> work -> c; c -> out (default) and c -> back_target as a declared back-edge."""
    data = valid_pipeline_dict()
    data["nodes"] = [{"id": "in", "type": "input"}, agent_node("work"),
                     {"id": "c", "type": "condition"}, {"id": "out", "type": "output"}]
    data["edges"] = [edge("in", "work"), edge("work", "c"), edge("c", "out", is_default=True),
                     edge("c", back_target, condition=predicate(), back_edge={"max_traversals": 3})]
    return data


def parallel_pipeline_dict() -> dict[str, Any]:
    """in -> p(parallel) -> {w1, w2} -> m(merge) -> out."""
    data = valid_pipeline_dict()
    data["nodes"] = [{"id": "in", "type": "input"}, {"id": "p", "type": "parallel"},
                     agent_node("w1"), agent_node("w2"),
                     {"id": "m", "type": "merge", "strategy": "all"}, {"id": "out", "type": "output"}]
    data["edges"] = [edge("in", "p"), edge("p", "w1"), edge("p", "w2"),
                     edge("w1", "m"), edge("w2", "m"), edge("m", "out")]
    return data


def to_spec(data: dict[str, Any]) -> PipelineSpec:
    return PipelineSpec.model_validate(copy.deepcopy(data))
