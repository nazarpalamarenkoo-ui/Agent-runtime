from pathlib import Path

from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.engine.reducers import BUILTIN_REDUCERS
from agent_runtime.mcp.contracts import McpRecipe, WorkingDirKind
from agent_runtime.mcp.manager import validate_workspace_directory_safety
from agent_runtime.security.contracts import PathJailViolation

SUPPORTED_NODE_TYPES: frozenset[str] = frozenset({
    "input",
    "agent",
    "output",
    "condition",
    "validator",
    "parallel",
    "merge",
    "knowledge_search",
    "http",
    "mcp_call",
    "code",
    "human_gate",
    "for_each",
    "model_infer",
})


class PreflightError(Exception):
    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.message)
        self.error = error


def preflight_check(
    spec: PipelineSpec,
    mcp_recipes: dict[str, McpRecipe] | None = None,
    *,
    secret_store: SecretStore | None = None,
    has_custom_adapter: bool = True,
    workspace_dir: Path | None = None,
    storage_home: Path | None = None,
) -> None:
    # 1. Validate workspace_dir safety
    if workspace_dir is not None:
        try:
            validate_workspace_directory_safety(workspace_dir, storage_home)
        except PathJailViolation as exc:
            err = StructuredError.create(
                code=ErrorCode.policy_denied,
                message=f"Invalid workspace directory: {exc}. Choose an isolated project folder.",
            )
            raise PreflightError(err) from exc

    # 2. Validate supported node types
    for node in spec.nodes:
        if node.type not in SUPPORTED_NODE_TYPES:
            err = StructuredError.create(
                code=ErrorCode.unsupported_feature,
                message=(
                    f"Engine v0 does not support node '{node.id}' of type '{node.type}'. "
                    f"Allowed types: {sorted(SUPPORTED_NODE_TYPES)}"
                ),
            )
            raise PreflightError(err)
        if getattr(node, "type", None) == "merge" and getattr(node, "reducer", None) is not None:
            reducer_id = getattr(node, "reducer")
            if reducer_id not in BUILTIN_REDUCERS:
                err = StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=(
                        f"Merge node '{node.id}' references unknown reducer '{reducer_id}'. "
                        f"Supported reducers: {sorted(BUILTIN_REDUCERS.keys())}"
                    ),
                )
                raise PreflightError(err)

    # 3. Validate edges
    node_map = {n.id: n for n in spec.nodes}
    forward_incoming_by_target: dict[str, list[str]] = {}

    for edge in spec.edges:
        if edge.back_edge is not None:
            if edge.back_edge.on_exhausted.value == "fallback" and edge.back_edge.fallback_node:
                if edge.back_edge.fallback_node not in node_map:
                    err = StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"Back-edge fallback_node '{edge.back_edge.fallback_node}' does not exist in pipeline",
                    )
                    raise PreflightError(err)
            continue

        forward_incoming_by_target.setdefault(edge.to, []).append(edge.from_)

    for target_id, sources in forward_incoming_by_target.items():
        if len(sources) > 1:
            target_node = node_map.get(target_id)
            all_from_conditions_or_exclusive = any(
                getattr(node_map.get(src), "type", None) == "condition" for src in sources
            )
            if getattr(target_node, "type", None) != "merge" and not all_from_conditions_or_exclusive:
                has_condition_ancestor = any(
                    getattr(n, "type", None) == "condition" for n in spec.nodes
                )
                if not has_condition_ancestor:
                    err = StructuredError.create(
                        code=ErrorCode.unsupported_feature,
                        message=(
                            f"Multiple unconditional incoming edges to non-merge node '{target_id}' "
                            f"(found {len(sources)}). Merge nodes are required for parallel multi-inputs."
                        ),
                    )
                    raise PreflightError(err)

    # 4. Validate LLM profiles (including fallbacks), budgets, and secrets
    for agent in spec.agents:
        profile_ids_to_check: list[str] = []
        primary_pid = spec.effective_llm_profile_id(agent)
        if primary_pid:
            profile_ids_to_check.append(primary_pid)
        profile_ids_to_check.extend(agent.fallback_llm_profiles)

        for profile_id in dict.fromkeys(profile_ids_to_check):
            if profile_id not in spec.llm_profiles:
                continue
            profile = spec.llm_profiles[profile_id]
            if profile.reserved_response_tokens >= profile.context_window:
                err = StructuredError.create(
                    code=ErrorCode.context_overflow,
                    message=(
                        f"LLM profile '{profile_id}' for agent '{agent.id}' has invalid context limits: "
                        f"reserved_response_tokens ({profile.reserved_response_tokens}) >= context_window ({profile.context_window})"
                    ),
                )
                raise PreflightError(err)

            if (
                not has_custom_adapter
                and secret_store is not None
                and str(profile.provider).lower() != "ollama"
            ):
                if secret_store.get_secret(profile.credentials_ref) is None:
                    err = StructuredError.create(
                        code=ErrorCode.llm_auth_error,
                        message=(
                            f"Secret '{profile.credentials_ref}' required by LLM profile '{profile_id}' "
                            f"(agent '{agent.id}') was not found. "
                            f"Run 'agentctl secrets set {profile.credentials_ref}' to configure it."
                        ),
                    )
                    raise PreflightError(err)

            for node in spec.nodes:
                if getattr(node, "type", None) == "agent" and getattr(node, "agent_id", None) == agent.id:
                    node_cfg = getattr(node, "config", None)
                    if node_cfg is not None:
                        obs_bytes = getattr(node_cfg, "max_observation_bytes", 64 * 1024)
                        approx_obs_tokens = obs_bytes // 3
                        max_avail = profile.context_window - profile.reserved_response_tokens
                        if approx_obs_tokens >= max_avail:
                            err = StructuredError.create(
                                code=ErrorCode.context_overflow,
                                message=(
                                    f"Configuration mismatch: node '{node.id}' max_observation_bytes ({obs_bytes}B ~ {approx_obs_tokens} tokens) "
                                    f"exceeds available window for profile '{profile_id}' ({max_avail} tokens). "
                                    f"Reduce max_observation_bytes or use a model with a larger context window."
                                ),
                            )
                            raise PreflightError(err)

    # 5. Validate MCP recipes, operations, working dirs, and env secrets
    direct_mcp_nodes = [node for node in spec.nodes if getattr(node, "type", None) == "mcp_call"]
    if direct_mcp_nodes and mcp_recipes is None:
        node = direct_mcp_nodes[0]
        raise PreflightError(StructuredError.create(
            code=ErrorCode.tool_failed,
            message=(
                f"MCP node '{node.id}' requires an active MCP registry. Start/configure the runtime MCP service "
                "and sync its built-in servers before starting this run."
            ),
        ))
    if mcp_recipes is not None:
        # Direct MCP nodes bypass AgentNode.allowed_tools. Validate them before
        # the run starts so missing integrations or credentials do not fail only
        # after upstream nodes have already consumed time and model tokens.
        for node in direct_mcp_nodes:
            tool_slug = str(getattr(node, "tool", ""))
            operation = str(getattr(node, "operation", ""))
            recipe = mcp_recipes.get(tool_slug)
            if recipe is None:
                raise PreflightError(StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=(
                        f"MCP node '{node.id}' requires server '{tool_slug}', but it is not registered. "
                        "Register the integration in MCP & Secrets, then retry the run."
                    ),
                ))
            if operation not in recipe.operations:
                raise PreflightError(StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=(
                        f"MCP node '{node.id}' calls '{tool_slug}.{operation}', but that operation is not "
                        "available in the registered server. Sync or re-register the server and choose an available operation."
                    ),
                ))
            if recipe.working_dir == WorkingDirKind.workspace and workspace_dir is None:
                raise PreflightError(StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=(
                        f"MCP node '{node.id}' uses '{tool_slug}', which requires a workspace. "
                        "Choose a project folder before starting the run."
                    ),
                ))
            if secret_store is not None:
                for env_var, cred_ref in recipe.env.items():
                    if secret_store.get_secret(cred_ref) is None:
                        hint = (
                            "Open MCP & Secrets, store the required credential, and retry."
                            if tool_slug in {"notion", "gmail"}
                            else f"Run 'agentctl secrets set {cred_ref}' to configure it."
                        )
                        raise PreflightError(StructuredError.create(
                            code=ErrorCode.tool_failed,
                            message=(
                                f"MCP node '{node.id}' cannot start: credential '{cred_ref}' required for "
                                f"{tool_slug}.{operation} ({env_var}) is missing. {hint}"
                            ),
                        ))

        for agent in spec.agents:
            for at in agent.allowed_tools:
                recipe = mcp_recipes.get(at.tool)
                if recipe is None:
                    err = StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=(
                            f"Tool '{at.tool}' required by agent '{agent.id}' has no local recipe. "
                            f"Run 'agentctl mcp add {at.tool} ...' to configure this MCP server locally."
                        ),
                    )
                    raise PreflightError(err)

                for op in at.operations:
                    if op not in recipe.operations:
                        err = StructuredError.create(
                            code=ErrorCode.policy_denied,
                            message=(
                                f"Operation '{op}' on tool '{at.tool}' (agent '{agent.id}') is not declared in local recipe. "
                                f"Update the MCP recipe '{at.tool}' to include operation '{op}'."
                            ),
                        )
                        raise PreflightError(err)

                if recipe.working_dir == WorkingDirKind.workspace and workspace_dir is None:
                    err = StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=(
                            f"MCP tool '{at.tool}' requires a workspace directory (working_dir='workspace'), "
                            f"but no workspace was provided for the run. Pass workspace='<path>' when starting the run."
                        ),
                    )
                    raise PreflightError(err)

                if secret_store is not None:
                    for env_var, cred_ref in recipe.env.items():
                        if secret_store.get_secret(cred_ref) is None:
                            err = StructuredError.create(
                                code=ErrorCode.internal_error,
                                message=(
                                    f"Secret '{cred_ref}' required for env '{env_var}' in MCP tool '{at.tool}' "
                                    f"was not found. Run 'agentctl secrets set {cred_ref}' to configure it."
                                ),
                            )
                            raise PreflightError(err)
