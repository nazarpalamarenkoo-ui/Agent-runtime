from pydantic import ValidationError
import pytest

from agent_runtime.contracts.agent import (
    AgentInstanceSpec,
    AllowedTool,
    KnowledgeConfig,
    KnowledgeMode,
    LLMProfile,
)


def test_llm_profile_valid() -> None:
    profile = LLMProfile(
        provider="openai",
        model="gpt-4o",
        credentials_ref="openai-key-prod",
    )
    assert profile.provider == "openai"
    assert profile.model == "gpt-4o"


def test_llm_profile_whitespace_forbidden() -> None:
    with pytest.raises(ValidationError):
        LLMProfile(
            provider="openai",
            model="gpt 4o mini",
            credentials_ref="key",
        )


def test_allowed_tool_invariants() -> None:
    with pytest.raises(ValidationError):
        AllowedTool(tool="search", operations=())

    with pytest.raises(ValidationError, match="Duplicate operations found"):
        AllowedTool(tool="search", operations=("query", "query"))

    tool = AllowedTool(tool="search", operations=("query", "fetch"))
    assert len(tool.operations) == 2


def test_agent_instance_spec_invariants() -> None:
    tool_1 = AllowedTool(tool="t1", operations=("op1",))
    tool_2 = AllowedTool(tool="t2", operations=("op1",))

    agent = AgentInstanceSpec(
        id="worker-1",
        profile="developer",
        skills=("python", "docker"),
        allowed_tools=(tool_1, tool_2),
    )
    assert agent.knowledge.mode == KnowledgeMode.auto

    with pytest.raises(ValidationError, match="Duplicate skills found"):
        AgentInstanceSpec(
            id="worker-2",
            profile="developer",
            skills=("python", "python"),
        )

    duplicate_tool = AllowedTool(tool="t1", operations=("op2",))
    with pytest.raises(ValidationError, match="Each tool in allowed_tools must be declared only once"):
        AgentInstanceSpec(
            id="worker-3",
            profile="developer",
            allowed_tools=(tool_1, duplicate_tool),
        )