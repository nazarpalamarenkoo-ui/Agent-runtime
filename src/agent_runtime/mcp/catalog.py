import json
import logging
import unicodedata
from typing import Any

from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.harness.tools import ToolDescriptor, ToolRegistry
from agent_runtime.mcp.contracts import McpRecipe, get_effective_recipe_docs
from agent_runtime.validation.schema_resolver import check_json_schema

logger = logging.getLogger(__name__)

MAX_SCHEMA_BYTES = 32 * 1024
MAX_SCHEMA_DEPTH = 10


class McpCatalogError(Exception):
    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.message)
        self.error = error


def sanitize_text(text: str, max_chars: int = 1024) -> str:
    cleaned = "".join(ch for ch in text if unicodedata.category(ch) != "Cf" and (ord(ch) >= 32 or ch in "\n\t"))
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def validate_schema_safety(schema: Any, depth: int = 0) -> None:
    if depth > MAX_SCHEMA_DEPTH:
        raise ValueError(f"Schema exceeds maximum allowed nesting depth of {MAX_SCHEMA_DEPTH}")

    if isinstance(schema, dict):
        for k, v in schema.items():
            if k == "$ref" and isinstance(v, str):
                if not v.startswith("#"):
                    raise ValueError(f"Only local fragment references starting with '#' are allowed in tool schema. Found: '{v}'")
            validate_schema_safety(v, depth + 1)
    elif isinstance(schema, list):
        for item in schema:
            validate_schema_safety(item, depth + 1)


def build_agent_tool_registry(
    agent_id: str,
    allowed_tools: tuple[AllowedTool, ...],
    recipe_map: dict[str, McpRecipe],
    server_tools_map: dict[str, list[Any]],
) -> ToolRegistry:
    descriptors: dict[str, ToolDescriptor] = {}

    for at in allowed_tools:
        tool_slug = at.tool
        recipe = recipe_map.get(tool_slug)
        if recipe is None:
            raise McpCatalogError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"Agent '{agent_id}' references tool '{tool_slug}', but no local recipe is configured.",
                )
            )

        recipe_docs = get_effective_recipe_docs(recipe)
        op_hints: dict[str, str] = recipe_docs.get("operation_hints", {})
        available_server_tools = {t.name: t for t in server_tools_map.get(tool_slug, [])}

        for op in at.operations:
            effect = recipe.operations.get(op)
            if effect is None:
                raise McpCatalogError(
                    StructuredError.create(
                        code=ErrorCode.policy_denied,
                        message=f"Operation '{op}' for tool '{tool_slug}' is not permitted by local recipe.",
                    )
                )

            server_tool = available_server_tools.get(op)
            if server_tool is None:
                raise McpCatalogError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"MCP server '{tool_slug}' does not provide operation '{op}' declared in allowed_tools.",
                    )
                )

            raw_desc = getattr(server_tool, "description", "") or ""
            hint_str = op_hints.get(op, "").strip()
            combined_desc = f"{raw_desc} | Rule ({effect.value}): {hint_str}" if hint_str else raw_desc
            safe_desc = sanitize_text(combined_desc, max_chars=1024)

            raw_schema = getattr(server_tool, "input_schema", getattr(server_tool, "inputSchema", {})) or {}
            raw_schema_bytes = len(json.dumps(raw_schema).encode("utf-8"))
            if raw_schema_bytes > MAX_SCHEMA_BYTES:
                raise McpCatalogError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"Tool '{tool_slug}.{op}' schema size ({raw_schema_bytes}B) exceeds limit ({MAX_SCHEMA_BYTES}B)",
                    )
                )

            try:
                validate_schema_safety(raw_schema)
                safe_schema = check_json_schema(raw_schema, origin=f"{tool_slug}.{op}")
            except Exception as err:
                raise McpCatalogError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"Tool '{tool_slug}.{op}' schema rejected: {err}",
                    )
                ) from err

            descriptor = ToolDescriptor(
                tool=tool_slug,
                operation=op,
                description=safe_desc,
                parameters_schema=safe_schema,
                effect=effect,
            )
            descriptors[f"{tool_slug}.{op}"] = descriptor
            descriptors[descriptor.advertised_name] = descriptor

    return ToolRegistry(descriptors=descriptors)