import pytest
from pydantic import ValidationError

from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.mcp.contracts import McpRecipe, WorkingDirKind


def test_recipe_valid_minimal():
    recipe = McpRecipe(
        slug="safe-tool",
        version="1.0.0",
        command="python",
        args=("-m", "my_tool"),
        operations={"read_data": ToolEffect.read},
    )
    assert recipe.slug == "safe-tool"
    assert recipe.command == "python"
    assert recipe.max_concurrent_calls == 4


@pytest.mark.parametrize("bad_cmd", [
    "python test.py",        
    "python; rm -rf /",      
    "cat | grep secret",     
    "tool && echo pwned",    
    "\"quoted_path\"",       
])
def test_recipe_command_metacharacters_rejected(bad_cmd: str):
    with pytest.raises(ValidationError, match="Command"):
        McpRecipe(
            slug="test-tool",
            version="1.0",
            command=bad_cmd,
            operations={"query": ToolEffect.read},
        )


@pytest.mark.parametrize("bad_slug", ["tool__bad", "tool__one", "bad__tool"])
def test_recipe_slug_cannot_contain_double_underscore(bad_slug: str):
    with pytest.raises(ValidationError, match="reserved for tool__operation"):
        McpRecipe(
            slug=bad_slug,
            version="1.0",
            command="python",
            operations={"query": ToolEffect.read},
        )

def test_recipe_slug_must_start_with_letter():
    with pytest.raises(ValidationError, match="String should match pattern"):
        McpRecipe(
            slug="__tool",
            version="1.0",
            command="python",
            operations={"query": ToolEffect.read},
        )
        
def test_recipe_operation_cannot_contain_double_underscore():
    with pytest.raises(ValidationError, match="must not contain '__'"):
        McpRecipe(
            slug="safe-tool",
            version="1.0",
            command="python",
            operations={"op__dangerous": ToolEffect.read},
        )


def test_recipe_env_rejects_raw_secret_values():
    with pytest.raises(ValidationError, match="looks like a raw secret value"):
        McpRecipe(
            slug="safe-tool",
            version="1.0",
            command="python",
            env={"API_KEY": "sk-proj-1234567890abcdef1234567890"},
            operations={"query": ToolEffect.read},
        )


def test_recipe_empty_operations_rejected():
    with pytest.raises(ValidationError):
        McpRecipe(
            slug="safe-tool",
            version="1.0",
            command="python",
            operations={},
        )