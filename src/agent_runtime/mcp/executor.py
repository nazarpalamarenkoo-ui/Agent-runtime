import inspect
import logging
from typing import Any
from collections.abc import Mapping

from agent_runtime.common.ids import CallId
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.tools import ToolExecutionFailed
from agent_runtime.mcp.contracts import McpRecipe
from agent_runtime.mcp.session import McpSession, McpTransportError

logger = logging.getLogger(__name__)


class McpToolExecutor:
    def __init__(
        self,
        get_session_fn,
        recipe_map: dict[str, McpRecipe],
    ) -> None:
        self.get_session_fn = get_session_fn
        self.recipe_map = recipe_map

    async def execute(
        self,
        call_id: CallId,
        tool: str,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> Any:
        recipe = self.recipe_map.get(tool)
        if recipe is None:
            raise ToolExecutionFailed(f"No recipe found for tool '{tool}'")

        effect = recipe.operations.get(operation)
        if effect is None:
            raise ToolExecutionFailed(
                f"Default-deny: operation '{operation}' is not configured in recipe for tool '{tool}'"
            )

        is_read = effect == ToolEffect.read
        attempts_allowed = 2 if is_read else 1
        eff_timeout = max(float(recipe.tool_timeout_seconds), 120.0) if operation == "run_check" else float(recipe.tool_timeout_seconds)

        for attempt_idx in range(attempts_allowed):
            session_result = self.get_session_fn(tool)
            session: McpSession = (
                await session_result if inspect.isawaitable(session_result) else session_result
            )

            try:
                res = await session.call_tool(
                    operation=operation,
                    arguments=dict(arguments),
                    timeout=eff_timeout,
                )
                return self._normalize_result(res, recipe)

            except TimeoutError:
                raise

            except McpTransportError:
                if attempt_idx < attempts_allowed - 1 and is_read:
                    logger.warning("Read tool '%s.%s' transport crashed, retrying on fresh session...", tool, operation)
                    continue
                raise

            except Exception as exc:
                if isinstance(exc, ToolExecutionFailed):
                    raise
                raise ToolExecutionFailed(f"MCP execution failed: {exc}") from exc

    def _normalize_result(self, mcp_response: Any, recipe: McpRecipe) -> Any:
        is_error = bool(
            getattr(mcp_response, "is_error", False)
            or getattr(mcp_response, "isError", False)
        )
        content_items = getattr(mcp_response, "content", [])

        extracted: list[Any] = []
        for item in content_items:
            item_type = getattr(item, "type", "text")
            if item_type == "text":
                extracted.append(getattr(item, "text", ""))
            else:
                extracted.append(f"[{item_type.upper()}_BLOB_REPRESENTATION]")

        final_data = extracted[0] if len(extracted) == 1 else extracted

        if len(str(final_data).encode("utf-8")) > recipe.max_result_bytes:
            raise ToolExecutionFailed(
                f"MCP result exceeded maximum allowed size of {recipe.max_result_bytes} bytes"
            )

        if is_error:
            raise ToolExecutionFailed(f"Tool returned is_error=True: {final_data}")

        return final_data