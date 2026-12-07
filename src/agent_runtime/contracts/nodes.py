from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from agent_runtime.contracts.base import (
    JsonData,
    SpecId,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
    validate_safe_relative_path,
)

MAX_SCHEMA_REF_LENGTH: Final[int] = 256
MAX_AGENT_ITERATIONS: Final[int] = 100
MAX_AGENT_TIMEOUT_SECONDS: Final[float] = 3600.0
MAX_RETRY_ATTEMPTS: Final[int] = 100


class SchemaRef(StrictModel):
    
    ref: str = Field(alias="$ref", max_length=MAX_SCHEMA_REF_LENGTH)

    @field_validator("ref", mode="after")
    @classmethod
    def _validate_path_safety(cls, v: str) -> str:
        validate_safe_relative_path(v)
        
        if not v.endswith(".json"):
            raise ValueError("Schema ref must point to a '.json' file")

        filename = v.split("/")[-1]
        if filename == ".json":
            raise ValueError("Schema ref filename cannot be empty before '.json'")

        return v


class ApprovalPolicyMode(StrEnum):
    strict = "strict"
    destructive_only = "destructive_only"
    autonomous = "autonomous"


class AgentNodeConfig(StrictModel):
    max_iterations: StrictInt = Field(default=12, ge=1, le=MAX_AGENT_ITERATIONS)
    timeout_seconds: StrictFiniteFloat = Field(default=120.0, gt=0.0, le=MAX_AGENT_TIMEOUT_SECONDS)
    task_instructions: str = Field(
        default="",
        max_length=10_000,
        description="Trusted instructions describing what the agent should accomplish.",
    )
    max_tool_calls: StrictInt = Field(default=24, ge=1, le=200)
    max_total_tokens: StrictInt = Field(default=60_000, ge=1)
    max_observation_bytes: StrictInt = Field(default=64 * 1024, ge=256)
    tool_timeout_seconds: StrictFiniteFloat = Field(default=20.0, gt=0.0, le=300.0)
    approval_mode: ApprovalPolicyMode = Field(
        default=ApprovalPolicyMode.destructive_only,
        description="Human approval policy: 'strict' (write+destructive), 'destructive_only', or 'autonomous'.",
    )
    allow_ask_human: bool = Field(
        default=False,
        description="If True, exposes built-in 'runtime__ask_human' tool so the agent can ask the operator questions.",
    )
    allow_skill_learning: bool = Field(
        default=False,
        description="If True, exposes built-in 'memory__save_skill' tool so the agent can record reusable project skills/lessons.",
    )
    allow_spawn_subagents: bool = Field(
        default=False,
        description="If True, exposes built-in 'runtime__spawn_subagents' tool to dynamically spawn sub-agents via HITL approval.",
    )
    is_planner: bool = Field(
        default=False,
        description="Marks this agent as the Principal/Planner node responsible for routing user feedback to target nodes.",
    )


class RetryPolicy(StrictModel):
    max_attempts: StrictInt = Field(default=1, ge=1, le=MAX_RETRY_ATTEMPTS)
    delay_seconds: StrictFiniteFloat = Field(default=1.0, ge=0.0)
    backoff_multiplier: StrictFiniteFloat = Field(default=2.0, ge=1.0)
    max_delay_seconds: StrictFiniteFloat = Field(default=60.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if self.max_delay_seconds < self.delay_seconds:
            raise ValueError(
                f"max_delay_seconds ({self.max_delay_seconds}) must be greater than or equal to "
                f"delay_seconds ({self.delay_seconds})"
            )
        if self.backoff_multiplier > 10.0:
            raise ValueError(
                f"backoff_multiplier ({self.backoff_multiplier}) cannot exceed 10.0"
            )
        return self


class MergeStrategy(StrEnum):
    all = "all"
    first_success = "first_success"
    reducer = "reducer"


class BaseNode(StrictModel):
    id: SpecId


class InputNode(BaseNode):
    type: Literal["input"]
    output_schema: SchemaRef | None = None


class AgentNode(BaseNode):
    type: Literal["agent"]
    agent_id: SpecId
    output_schema: SchemaRef
    config: AgentNodeConfig = Field(default_factory=AgentNodeConfig)
    retry: RetryPolicy | None = None


class ConditionNode(BaseNode):
    type: Literal["condition"]


class ParallelNode(BaseNode):
    type: Literal["parallel"]


class MergeNode(BaseNode):
    type: Literal["merge"]
    strategy: MergeStrategy
    reducer: SpecId | None = None
    output_schema: SchemaRef | None = None

    @model_validator(mode="after")
    def _validate_reducer_invariant(self) -> Self:
        if self.strategy == MergeStrategy.reducer:
            if self.reducer is None:
                raise ValueError("reducer is required when strategy is 'reducer'")
        else:
            if self.reducer is not None:
                raise ValueError(
                    f"reducer must be None when strategy is '{self.strategy.value}'"
                )
        return self


class OutputNode(BaseNode):
    type: Literal["output"]
    output_schema: SchemaRef | None = None


class ToolNode(BaseNode):
    type: Literal["tool"]
    output_schema: SchemaRef


class KnowledgeSearchNode(BaseNode):
    type: Literal["knowledge_search"]
    output_schema: SchemaRef


class ValidatorNode(BaseNode):
    type: Literal["validator"]
    output_schema: SchemaRef


class HttpNode(BaseNode):
    type: Literal["http"]
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    url: str = Field(min_length=1, max_length=2048)
    headers: Mapping[str, str] = Field(default_factory=dict)
    query_params: Mapping[str, str] = Field(default_factory=dict)
    body: JsonData = None
    credentials_ref: SpecId | None = None
    timeout_seconds: StrictFiniteFloat = Field(default=30.0, gt=0.0, le=300.0)
    fail_on_error_status: bool = True
    output_schema: SchemaRef | None = None


class McpCallNode(BaseNode):
    type: Literal["mcp_call"]
    tool: SpecId
    operation: str = Field(min_length=1, max_length=128)
    arguments: Mapping[str, Any] = Field(default_factory=dict)
    timeout_seconds: StrictFiniteFloat = Field(default=60.0, gt=0.0, le=600.0)
    output_schema: SchemaRef | None = None


class CodeNode(BaseNode):
    type: Literal["code"]
    language: Literal["python", "node"] = "python"
    script: str = Field(min_length=1, max_length=50_000)
    timeout_seconds: StrictFiniteFloat = Field(default=60.0, gt=0.0, le=300.0)
    output_schema: SchemaRef | None = None


class HumanGateNode(BaseNode):
    type: Literal["human_gate"]
    prompt: str = Field(default="Review upstream output and approve to continue.", max_length=4000)
    require_feedback: bool = False
    output_schema: SchemaRef | None = None


class ForEachNode(BaseNode):
    type: Literal["for_each"]
    items_field: str = Field(default="items", min_length=1, max_length=200)
    mode: Literal["code", "http", "mcp_call"] = "code"
    language: Literal["python", "node"] = "python"
    script: str = Field(default="", max_length=50_000)
    url: str = Field(default="", max_length=2048)
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "POST"
    headers: Mapping[str, str] = Field(default_factory=dict)
    tool: SpecId | None = None
    operation: str = Field(default="", max_length=128)
    arguments: Mapping[str, Any] = Field(default_factory=dict)
    max_concurrency: StrictInt = Field(default=4, ge=1, le=16)
    timeout_seconds: StrictFiniteFloat = Field(default=60.0, gt=0.0, le=300.0)
    output_schema: SchemaRef | None = None


class ModelInferNode(BaseNode):
    type: Literal["model_infer"]
    driver: str = Field(default="custom_http", min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=200)
    task: Literal[
        "text",
        "image_generate",
        "image_edit",
        "audio_tts",
        "audio_stt",
        "video_generate",
        "embedding",
        "custom",
    ] = "custom"
    endpoint: str | None = Field(default=None, max_length=2048)
    credentials_ref: SpecId | None = None
    params: Mapping[str, Any] = Field(default_factory=dict)
    output_dir: str = Field(default="assets", max_length=200)
    timeout_seconds: StrictFiniteFloat = Field(default=180.0, gt=0.0, le=1800.0)
    output_schema: SchemaRef | None = None


NodeSpec = Annotated[
    InputNode
    | AgentNode
    | ConditionNode
    | ParallelNode
    | MergeNode
    | OutputNode
    | ToolNode
    | KnowledgeSearchNode
    | ValidatorNode
    | HttpNode
    | McpCallNode
    | CodeNode
    | HumanGateNode
    | ForEachNode
    | ModelInferNode,
    Field(discriminator="type"),
]
