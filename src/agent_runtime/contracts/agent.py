from urllib.parse import urlparse
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, StringConstraints, field_validator, model_validator
from agent_runtime.contracts.base import SpecId, StrictFiniteFloat, StrictInt, StrictModel, find_duplicates

LLMModelName = Annotated[
    str,
    StringConstraints(
        pattern=r"^\S+$",
        min_length=1,
        max_length=200,
    ),
]

OperationName = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_./-]*$",
        min_length=1,
        max_length=128,
    ),
]

class KnowledgeMode(StrEnum):
    auto = "auto"
    required = "required"
    off = "off"

class LLMProfile(StrictModel):
    provider: SpecId = Field(
        description="LLM provider identifier (e.g., 'openrouter', 'grok', 'openai', 'local_vllm')."
    )
    model: LLMModelName = Field(
        description="Provider-specific model identifier without whitespace."
    )
    credentials_ref: SpecId = Field(
        description="Keyring/vault entry identifier for credential resolution."
    )
    base_url: str | None = Field(
        default=None,
        max_length=2048,
        description="Optional custom API endpoint URL.",
    )
    context_window: StrictInt = Field(
        default=32_768,
        ge=1024,
        description="Total context window limit in tokens for the model.",
    )
    reserved_response_tokens: StrictInt = Field(
        default=2048,
        ge=1,
        description="Tokens reserved exclusively for the model generation/completion.",
    )
    safety_margin_ratio: StrictFiniteFloat = Field(
        default=0.1,
        ge=0.0,
        le=0.5,
        description="Conservative margin fraction to absorb estimation variances.",
    )
    bytes_per_token: StrictFiniteFloat = Field(
        default=2.5,
        gt=1.0,
        le=10.0,
        description="Model-specific token calibration ratio (UTF-8 bytes per token).",
    )
    fallback_profiles: tuple[SpecId, ...] = Field(
        default=(),
        max_length=8,
        description="Ordered fallback LLMProfile IDs to try automatically on 429/503/timeout.",
    )

    @field_validator("base_url", mode="after")
    @classmethod
    def _validate_base_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        parsed = urlparse(v)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"base_url '{v}' must be an absolute URL with scheme and host")
        if parsed.username or parsed.password:
            raise ValueError("base_url must not contain embedded user credentials")
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"base_url scheme must be 'https' (or 'http' for localhost), got '{parsed.scheme}'")
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "http" and host not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"Insecure scheme 'http' is only allowed for localhost, not '{host}'")
        if parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain query parameters or fragments")
        return v.rstrip("/")

    @model_validator(mode="after")
    def _validate_token_budgets(self) -> Self:
        if self.reserved_response_tokens >= self.context_window:
            raise ValueError(
                f"reserved_response_tokens ({self.reserved_response_tokens}) must be less than "
                f"context_window ({self.context_window})"
            )
        return self

class AllowedTool(StrictModel):
    tool: SpecId = Field(
        description="MCP recipe / tool identifier."
    )
    operations: tuple[OperationName, ...] = Field(
        min_length=1,
        description="Tuple of explicitly allowed operations (at least one required).",
    )

    @model_validator(mode="after")
    def _validate_unique_operations(self) -> Self:
        if duplicates := find_duplicates(self.operations):
            raise ValueError(f"Duplicate operations found: {', '.join(duplicates)}")
        return self


class KnowledgeConfig(StrictModel):
    mode: KnowledgeMode = Field(
        default=KnowledgeMode.auto,
        description=(
            "Automatic memory retrieval mode. 'auto' includes workspace notes/shared skills only when the agent has "
            "filesystem access, plus relevant run episodes; 'required' includes workspace memory; 'off' disables "
            "automatic memory retrieval while keeping explicitly assigned skills."
        ),
    )


class AgentInstanceSpec(StrictModel):
    id: SpecId = Field(
        description="Unique agent instance identifier within the pipeline."
    )
    profile: SpecId = Field(
        description="Base system role profile identifier from the ConfigBundle."
    )
    role_instructions: str = Field(
        default="",
        max_length=10_000,
        description="Detailed domain role instructions written by pipeline author.",
    )
    llm_profile: SpecId | None = Field(
        default=None,
        description="Specific LLM profile identifier. If None, inherits the pipeline default profile.",
    )
    fallback_llm_profiles: tuple[SpecId, ...] = Field(
        default=(),
        description="Optional fallback LLM profile IDs used automatically on 429 rate-limit, 503 unavailable, or timeout.",
    )
    skills: tuple[SpecId, ...] = Field(
        default=(),
        description="Tuple of skill identifiers assigned to the agent. Defaults to empty.",
    )
    allowed_tools: tuple[AllowedTool, ...] = Field(
        default=(),
        description="Tuple of explicitly permitted tools and operations (default-deny).",
    )
    knowledge: KnowledgeConfig = Field(
        default_factory=KnowledgeConfig,
        description="Knowledge base interaction settings.",
    )

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        if duplicates := find_duplicates(self.skills):
            raise ValueError(f"Duplicate skills found: {', '.join(duplicates)}")

        if duplicates := find_duplicates(tool_entry.tool for tool_entry in self.allowed_tools):
            raise ValueError(
                f"Each tool in allowed_tools must be declared only once. Duplicate tools: {', '.join(duplicates)}"
            )

        return self
