import hashlib
import json
from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from agent_runtime.contracts.agent import AgentInstanceSpec, LLMProfile
from agent_runtime.contracts.base import (
    SpecId,
    StrictInt,
    StrictModel,
    find_duplicates,
)
from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.nodes import NodeSpec

MAX_PIPELINE_NAME_LENGTH: Final[int] = 200
MAX_NODES: Final[int] = 200
MAX_AGENTS: Final[int] = 100
MAX_EDGES: Final[int] = 1000
MAX_LLM_PROFILES: Final[int] = 50


class PipelineMeta(StrictModel):

    id: SpecId
    name: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=MAX_PIPELINE_NAME_LENGTH,
        ),
    ]
    version: StrictInt = Field(ge=1)


class PipelineSpec(StrictModel):

    schema_version: Literal[1]
    pipeline: PipelineMeta
    interactive_review: bool = False
    default_llm_profile: SpecId | None = None
    llm_profiles: Mapping[SpecId, LLMProfile] = Field(
        default_factory=dict,
        max_length=MAX_LLM_PROFILES,
    )
    agents: tuple[AgentInstanceSpec, ...] = Field(
        default=(),
        max_length=MAX_AGENTS,
    )
    nodes: tuple[NodeSpec, ...] = Field(
        min_length=1,
        max_length=MAX_NODES,
    )
    edges: tuple[EdgeSpec, ...] = Field(
        default=(),
        max_length=MAX_EDGES,
    )

    @model_validator(mode="after")
    def _validate_structural_uniqueness(self) -> Self:
        node_ids = [node.id for node in self.nodes]
        duplicate_nodes = find_duplicates(node_ids)
        if duplicate_nodes:
            raise ValueError(f"Duplicate node IDs found in pipeline: {sorted(duplicate_nodes)}")

        agent_ids = [agent.id for agent in self.agents]
        duplicate_agents = find_duplicates(agent_ids)
        if duplicate_agents:
            raise ValueError(f"Duplicate agent IDs found in pipeline: {sorted(duplicate_agents)}")

        return self

    def effective_llm_profile_id(self, agent: AgentInstanceSpec) -> SpecId | None:
        if agent.llm_profile is not None:
            return agent.llm_profile
        return self.default_llm_profile


def canonical_json(spec: PipelineSpec) -> str:
    payload = spec.model_dump(mode="json", by_alias=True)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_spec_hash(canonical_json_str: str) -> str:
    return hashlib.sha256(canonical_json_str.encode("utf-8")).hexdigest()