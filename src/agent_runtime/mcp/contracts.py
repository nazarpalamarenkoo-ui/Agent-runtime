from collections.abc import Mapping
from enum import StrEnum
import re
from typing import Annotated, Any, Final, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from agent_runtime.contracts.agent import OperationName
from agent_runtime.contracts.base import (
    Sha256Hex,
    SpecId,
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
)
from agent_runtime.contracts.tool_calls import ToolEffect

MAX_RECIPE_COMMAND_LENGTH: Final[int] = 256
MAX_RECIPE_TIMEOUT_SECONDS: Final[float] = 3600.0
MAX_RESULT_BYTES_LIMIT: Final[int] = 50 * 1024 * 1024
DEFAULT_MAX_RESULT_BYTES: Final[int] = 10 * 1024 * 1024

FORBIDDEN_COMMAND_CHARS: Final[frozenset[str]] = frozenset({
    ";", "&", "|", "`", "$", "(", ")", "<", ">", "\n", "\r", "\"", "'",
})

BUILTIN_MCP_DOCS: Final[dict[str, dict[str, Any]]] = {
    "fs": {
        "description": "Sandboxed local workspace filesystem, line/patch editor, and project CLI runner (uv, python, pip, pytest, ruff, mypy, alembic, node, npm, npx, tsc, vitest, eslint, docker, git).",
        "usage_guide": (
            "1. INSPECT: Use 'list_dir', 'grep', 'read', 'read_outline', and 'read_range' to inspect the workspace before editing.\n"
            "2. EDIT: Use 'write_file' for new files, and 'patch' or 'edit_lines' for targeted edits on existing files. Use 'delete_file' / 'move_file' for cleanup.\n"
            "3. VERIFY: Run real tests, linters, and build commands via 'run_check' and fix any errors before completing."
        ),
        "operation_hints": {
            "list_dir": "Discover workspace directory tree.",
            "read": "Read text/code files or extract text from .pdf/.docx/.xlsx.",
            "read_outline": "Get AST classes, functions, and line numbers without loading full file bodies.",
            "read_range": "Read exact lines (start_line..end_line) with line numbers before calling edit_lines or patch.",
            "grep": "Search symbols/text across workspace without opening every file.",
            "write_file": "Create or overwrite a file in workspace.",
            "patch": "Replace an exact unique substring in an existing file (or old_text='__APPEND__').",
            "edit_lines": "Replace an inclusive 1-based line range [start_line..end_line] in an existing file.",
            "delete_file": "Delete a file in workspace.",
            "move_file": "Move or rename a file in workspace.",
            "run_check": "Run a verification or build command ('uv', 'python', 'pip', 'pytest', 'ruff', 'mypy', 'alembic', 'node', 'npm', 'npx', 'tsc', 'vitest', 'eslint', 'docker', 'git', 'curl') in 'cwd'; no shell chaining.",
        },
        "examples": (
            'fs__run_check({"command": "pytest", "args": ["-q"], "cwd": "."})',
            'fs__run_check({"command": "npm", "args": ["run", "build"], "cwd": "frontend"})',
        ),
    },
    "web": {
        "description": "SSRF-protected web research (DuckDuckGo + fetch) and headless Chromium workspace UI preview & interactive DOM testing.",
        "usage_guide": (
            "1. FRONTEND VERIFICATION: Whenever you build or edit frontend HTML/JS/React files, call 'preview_workspace' (e.g. entry_path='frontend/index.html') "
            "to inspect rendered DOM elements, layout warnings, console_errors, and network_errors.\n"
            "2. EXTERNAL RESEARCH: Use 'search_web' and 'fetch_page' for public documentation; use 'browser_open' + 'browser_act' for JS-heavy external sites."
        ),
        "operation_hints": {
            "preview_workspace": "Serve workspace over local HTTP and inspect DOM, console errors, and layout in headless Chromium.",
            "fetch_page": "Fetch a public URL (http/https) and extract readable text/JSON.",
            "search_web": "Search the public web for docs/APIs.",
            "browser_open": "Open a public URL in headless Chromium.",
            "browser_snapshot": "Capture current browser DOM elements and console/network errors.",
            "browser_act": "Interact with an element by numeric data-ar-id (click, fill, press_enter, scroll_down).",
        },
        "examples": (
            'web__preview_workspace({"entry_path": "frontend/index.html", "wait_ms": 1500})',
        ),
    },
}


class WorkingDirKind(StrEnum):
    none = "none"
    workspace = "workspace"


class McpRecipe(StrictModel):
    slug: SpecId
    version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    content_hash: Sha256Hex | None = None
    command: Annotated[str, StringConstraints(min_length=1, max_length=MAX_RECIPE_COMMAND_LENGTH)]
    args: tuple[str, ...] = Field(default=())
    env: Mapping[str, SpecId] = Field(default_factory=dict)
    working_dir: WorkingDirKind = Field(default=WorkingDirKind.none)
    operations: Mapping[OperationName, ToolEffect] = Field(min_length=1)
    description: str = Field(default="", max_length=1000)
    usage_guide: str = Field(default="", max_length=4000)
    operation_hints: Mapping[OperationName, str] = Field(default_factory=dict)
    examples: tuple[str, ...] = Field(default=())
    startup_timeout_seconds: StrictFiniteFloat = Field(default=10.0, gt=0.0, le=120.0)
    tool_timeout_seconds: StrictFiniteFloat = Field(default=30.0, gt=0.0, le=MAX_RECIPE_TIMEOUT_SECONDS)
    shutdown_timeout_seconds: StrictFiniteFloat = Field(default=5.0, gt=0.0, le=60.0)
    max_result_bytes: StrictInt = Field(default=DEFAULT_MAX_RESULT_BYTES, ge=1024, le=MAX_RESULT_BYTES_LIMIT)
    max_concurrent_calls: StrictInt = Field(default=4, ge=1, le=16)

    @field_validator("slug", mode="after")
    @classmethod
    def _validate_slug_delimiters(cls, v: SpecId) -> SpecId:
        if "__" in v:
            raise ValueError(f"Recipe slug '{v}' must not contain '__' (reserved for tool__operation tokenization)")
        return v

    @field_validator("command", mode="after")
    @classmethod
    def _validate_command_safety(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Command cannot be empty")
        if any(c.isspace() for c in clean):
            raise ValueError(f"Command '{v}' contains whitespace. Arguments must be passed via 'args', not command line.")
        for char in FORBIDDEN_COMMAND_CHARS:
            if char in clean:
                raise ValueError(f"Command contains forbidden shell metacharacter '{char}'")
        return clean

    @model_validator(mode="after")
    def _validate_operations_and_env(self) -> Self:
        for op in self.operations.keys():
            if "__" in op:
                raise ValueError(f"Operation name '{op}' must not contain '__'")

        for var_name, secret_ref in self.env.items():
            if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", var_name):
                raise ValueError(f"Invalid environment variable name '{var_name}'")
            if secret_ref.startswith(("sk-", "ghp_", "AKIA")):
                raise ValueError(f"env['{var_name}'] looks like a raw secret value, must be a credentials_ref SpecId")

        return self


def get_effective_recipe_docs(recipe: McpRecipe) -> dict[str, Any]:
    """Returns normalized MCP docs from mcp_servers.json with built-in fallbacks."""
    builtin = BUILTIN_MCP_DOCS.get(recipe.slug, {})
    merged_hints: dict[str, str] = dict(builtin.get("operation_hints", {}))
    merged_hints.update({str(k): str(v) for k, v in recipe.operation_hints.items() if str(v).strip()})
    return {
        "description": recipe.description.strip() or str(builtin.get("description", "")),
        "usage_guide": recipe.usage_guide.strip() or str(builtin.get("usage_guide", "")),
        "operation_hints": merged_hints,
        "examples": list(recipe.examples) if recipe.examples else list(builtin.get("examples", ())),
    }


class McpRecipeFile(StrictModel):
    schema_version: Literal[1] = 1
    recipes: Mapping[SpecId, McpRecipe] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_keys_match_slugs(self) -> Self:
        for key, recipe in self.recipes.items():
            if key != recipe.slug:
                raise ValueError(f"Dictionary key '{key}' does not match recipe slug '{recipe.slug}'")
        return self