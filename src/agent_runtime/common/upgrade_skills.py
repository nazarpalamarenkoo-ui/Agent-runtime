from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any

from agent_runtime.common.project_state import ProjectManifest


@dataclass(frozen=True)
class UpgradePack:
    id: str
    title: str
    description: str
    category: str
    scope: str  # "runtime" | "workspace" | "both"
    skill_instructions: str


BUILTIN_UPGRADE_PACKS: tuple[UpgradePack, ...] = (
    UpgradePack(
        id="runtime_sqlite_to_postgres",
        title="Runtime Storage: SQLite → PostgreSQL",
        description="Add PostgreSQL backend support to agent-runtime storage alongside SQLite (DSN config, migrations, docker-compose, tests).",
        category="storage",
        scope="both",
        skill_instructions=(
            "SELF-UPGRADE SKILL: Add PostgreSQL Storage Support\n"
            "1. Inspect the storage layer (`src/agent_runtime/storage/database.py`, `connection.py`, `migrations.py`, `sql/`) and `pyproject.toml`.\n"
            "2. Keep existing SQLite tests 100% working by default, and add configurable PostgreSQL DSN support (`AGENT_RUNTIME_DB_URL=postgresql://...`) using `psycopg` or `asyncpg`.\n"
            "3. Translate SQLite-specific pragmas/syntax cleanly behind a dialect/backend abstraction and add `postgres:16-alpine` to `docker-compose.yml`.\n"
            "4. Update `.agent_project.json` (`stack.database = 'postgresql'`) and run `pytest` via `fs__run_check` to verify all storage tests pass."
        ),
    ),
    UpgradePack(
        id="runtime_add_redis",
        title="Runtime Cache & PubSub: Add Redis",
        description="Integrate optional Redis caching & live event pub/sub into agent-runtime with graceful local fallback when Redis is off.",
        category="cache",
        scope="both",
        skill_instructions=(
            "SELF-UPGRADE SKILL: Add Redis Caching & Live Event Pub/Sub\n"
            "1. Inspect `src/agent_runtime/llm/live_stream.py`, `src/agent_runtime/daemon/app.py`, and `pyproject.toml`.\n"
            "2. Add `redis` dependency and create a clean `src/agent_runtime/common/redis_cache.py` helper controlled by `AGENT_RUNTIME_REDIS_URL` with automatic in-memory fallback when Redis is unavailable.\n"
            "3. Wire optional Redis caching/pub-sub into live stream progress or read-heavy endpoints without breaking offline local runs.\n"
            "4. Add `redis:7-alpine` to `docker-compose.yml`, write unit tests verifying both Redis-mocked and fallback modes, and run `pytest` via `fs__run_check`."
        ),
    ),
    UpgradePack(
        id="runtime_add_node_type",
        title="Runtime Engine: Add Dynamic Node Type",
        description="Extend agent-runtime with a new deterministic n8n-style node type (contracts, executor, factory, validator, UI, tests).",
        category="engine",
        scope="runtime",
        skill_instructions=(
            "SELF-UPGRADE SKILL: Add New Node Type to agent-runtime\n"
            "1. Inspect `src/agent_runtime/contracts/nodes.py`, `src/agent_runtime/engine/executors/factory.py`, `src/agent_runtime/validation/rules/`, and `ui/src/components/GraphBuilderTab.tsx`.\n"
            "2. Define the new Pydantic v2 node model in `contracts/nodes.py` and add it to the `NodeSpec` union.\n"
            "3. Implement its executor in `src/agent_runtime/engine/executors/` and register it in `factory.py`.\n"
            "4. Ensure pipeline validation (`tests/validation/`) and engine execution (`tests/engine/`) support the new node type, and add dedicated unit tests.\n"
            "5. Run `pytest` via `fs__run_check` (and `npm run build` in `ui/` if UI files were updated)."
        ),
    ),
    UpgradePack(
        id="runtime_add_mcp_server",
        title="Runtime Tools: Add Built-in MCP Server",
        description="Create and register a new built-in MCP tool server in src/agent_runtime/tools/ with docs, mcp sync registration, and tests.",
        category="mcp",
        scope="runtime",
        skill_instructions=(
            "SELF-UPGRADE SKILL: Add Built-in MCP Server to agent-runtime\n"
            "1. Inspect existing servers in `src/agent_runtime/tools/` (e.g. `http_mcp_server.py`, `telegram_mcp_server.py`), `src/agent_runtime/mcp/contracts.py` (`BUILTIN_MCP_DOCS`), and `src/agent_runtime/cli/main.py` (`mcp sync`).\n"
            "2. Implement the new MCP server module in `src/agent_runtime/tools/` with strict input validation and safe error handling.\n"
            "3. Add its documentation in `BUILTIN_MCP_DOCS` and register it in `cli/main.py` (`builtins_to_sync`).\n"
            "4. Write unit tests in `tests/mcp/` and run `pytest` via `fs__run_check` until all tests pass."
        ),
    ),
)

UPGRADE_PACKS_BY_ID: dict[str, UpgradePack] = {p.id: p for p in BUILTIN_UPGRADE_PACKS}


def list_upgrade_packs_dicts(*, is_runtime: bool = True) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for p in BUILTIN_UPGRADE_PACKS:
        if is_runtime and p.scope not in ("runtime", "both"):
            continue
        if not is_runtime and p.scope not in ("workspace", "both"):
            continue
        out.append({
            "id": p.id,
            "title": p.title,
            "description": p.description,
            "category": p.category,
            "scope": p.scope,
        })
    return out


def build_upgrade_pipeline_spec(
    *,
    prompt: str,
    manifest: ProjectManifest,
    provider: str,
    model: str,
    credentials_ref: str,
    upgrade_pack_id: str | None = None,
    fs_operations: Sequence[str] = (
        "list_dir",
        "read",
        "read_outline",
        "read_range",
        "grep",
        "write_file",
        "patch",
        "edit_lines",
        "delete_file",
        "move_file",
        "run_check",
    ),
    extra_tools: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Builds a fast, single-node Self-Upgrade / Incremental Upgrade PipelineSpec + inline schema."""
    pack = UPGRADE_PACKS_BY_ID.get(upgrade_pack_id) if upgrade_pack_id else None
    mode_label = "AGENT-RUNTIME SELF-UPGRADE" if manifest.is_runtime_repo else "INCREMENTAL WORKSPACE UPGRADE"

    task_parts: list[str] = [
        f"{mode_label} TASK:\n{prompt.strip() or (pack.title if pack else 'Extend runtime capabilities')}",
    ]
    if pack is not None:
        task_parts.append(pack.skill_instructions)

    manifest_json = json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False)
    task_parts.append(
        f"ENVIRONMENT MANIFEST:\n```json\n{manifest_json}\n```\n\n"
        "STRICT SAFETY & VERIFICATION RULES:\n"
        "1. First inspect relevant existing files (`fs__list_dir`, `fs__read`, `fs__grep`) before editing.\n"
        "2. Make clean, minimal-diff, backwards-compatible edits (`fs__patch` / `fs__edit_lines` / `fs__write_file`). Never break existing contracts or tests.\n"
        "3. Write unit tests for any new capability you add.\n"
        "4. Run verification via `fs__run_check` (e.g., `pytest` on affected tests, and `npm run build` in `ui` if you modified UI files) until all checks pass.\n"
        "5. Return concise JSON with `status`, `summary`, and `created_files` (list of created/modified files)."
    )

    allowed_tools: list[dict[str, Any]] = [{"tool": "fs", "operations": list(fs_operations)}]
    if extra_tools:
        for slug, ops in extra_tools.items():
            if slug != "fs" and ops:
                allowed_tools.append({"tool": slug, "operations": list(ops)})

    prof_id = "llm_self_upgrade"
    role_text = (
        "You are a Principal Core Engineer extending the agent-runtime platform itself. "
        "You deeply understand its modular architecture (contracts, engine, harness, llm, mcp, tools, storage, daemon, ui) "
        "and always preserve backwards compatibility and passing pytest suites."
        if manifest.is_runtime_repo
        else "You are a Senior Full-Stack Engineer performing a clean, minimal-diff incremental upgrade on an existing codebase."
    )

    spec: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": {
            "id": f"self_upgrade_{pack.id}" if pack else "runtime_self_upgrade",
            "name": f"Self-Upgrade: {pack.title}" if pack else "Runtime Self-Upgrade",
            "version": 1,
        },
        "interactive_review": False,
        "default_llm_profile": prof_id,
        "llm_profiles": {
            prof_id: {
                "provider": provider.strip().lower(),
                "model": model.strip(),
                "credentials_ref": credentials_ref.strip(),
                "context_window": 65536 if provider.strip().lower() in ("gemini", "google") else 32768,
                "reserved_response_tokens": 4096,
            }
        },
        "agents": [
            {
                "id": "ag_runtime_upgrader",
                "profile": "runtime_architect",
                "role_instructions": role_text,
                "llm_profile": prof_id,
                "allowed_tools": allowed_tools,
            }
        ],
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "runtime_upgrader",
                "type": "agent",
                "agent_id": "ag_runtime_upgrader",
                "output_schema": {"$ref": "schemas/step_output.json"},
                "config": {
                    "max_iterations": 35,
                    "max_tool_calls": 80,
                    "timeout_seconds": 600.0,
                    "tool_timeout_seconds": 120.0,
                    "approval_mode": "destructive_only",
                    "allow_ask_human": False,
                    "allow_skill_learning": True,
                    "allow_spawn_subagents": False,
                    "is_planner": False,
                    "task_instructions": "\n\n".join(task_parts),
                },
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "runtime_upgrader"},
            {"from": "runtime_upgrader", "to": "out"},
        ],
    }

    schemas = {
        "schemas/step_output.json": {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "summary": {"type": "string"},
                "created_files": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["status", "summary"],
        }
    }
    return spec, schemas
