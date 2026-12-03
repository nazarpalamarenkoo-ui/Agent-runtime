from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from agent_runtime.common.ids import IdGenerator
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.tools import ToolDescriptor
from agent_runtime.llm.contracts import ToolDefinition
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import memory as memory_repo

ASK_HUMAN_TOOL_SLUG = "runtime"
ASK_HUMAN_OPERATION = "ask_human"
MEMORY_TOOL_SLUG = "memory"
SAVE_SKILL_OPERATION = "save_skill"
SPAWN_SUBAGENTS_OPERATION = "spawn_subagents"

SPAWN_SUBAGENTS_DESCRIPTOR = ToolDescriptor(
    tool=SpecId(ASK_HUMAN_TOOL_SLUG),
    operation=SPAWN_SUBAGENTS_OPERATION,
    description=(
        "Dynamically spawn a team of specialized sub-agents in the execution graph when the task is complex. "
        "Requires human operator approval via HITL Gate. Each spawned sub-agent gets file tools ('fs') to create its assigned files."
    ),
    parameters_schema={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Explanation of why these specialists are needed and how the architecture is split.",
            },
            "execution_mode": {
                "type": "string",
                "enum": ["parallel", "sequential"],
                "description": "Run sub-agents in 'parallel' (simultaneously) or 'sequential' (wave by wave).",
            },
            "shared_contract": {
                "type": "string",
                "description": "Strict shared contract (exact filenames, schemas, function signatures, imports) all sub-agents must obey.",
            },
            "default_provider": {"type": "string"},
            "default_model": {"type": "string"},
            "default_credentials_ref": {"type": "string"},
            "subagents": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "profile": {"type": "string"},
                        "provider": {"type": "string"},
                        "model": {"type": "string"},
                        "credentials_ref": {"type": "string"},
                        "role_instructions": {"type": "string"},
                        "task_instructions": {"type": "string"},
                    },
                    "required": ["id", "task_instructions"],
                    "additionalProperties": True,
                },
            },
        },
        "required": ["subagents"],
        "additionalProperties": True,
    },
    effect=ToolEffect.destructive,
)

ASK_HUMAN_DESCRIPTOR = ToolDescriptor(
    tool=SpecId(ASK_HUMAN_TOOL_SLUG),
    operation=ASK_HUMAN_OPERATION,
    description=(
        "Ask the human operator clarifying questions when critical requirements are missing or confirmation is needed."
    ),
    parameters_schema={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "Clear question(s) for the human operator.",
            },
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of suggested choices.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
    effect=ToolEffect.write,
)

SAVE_SKILL_DESCRIPTOR = ToolDescriptor(
    tool=SpecId(MEMORY_TOOL_SLUG),
    operation=SAVE_SKILL_OPERATION,
    description="Save a concise, reusable project skill, convention, or lesson learned for future runs.",
    parameters_schema={
        "type": "object",
        "properties": {
            "slug": {
                "type": "string",
                "pattern": "^[a-zA-Z][a-zA-Z0-9_-]*$",
                "description": "Short identifier for the skill (e.g., 'dom_button_rules').",
            },
            "title": {
                "type": "string",
                "description": "Short title of the rule or skill.",
            },
            "rule": {
                "type": "string",
                "description": "Concise actionable rule or lesson learned (max 1000 chars).",
            },
        },
        "required": ["slug", "title", "rule"],
        "additionalProperties": False,
    },
    effect=ToolEffect.read,
)


def _compact_json_schema(schema: Any, *, depth: int = 0) -> Any:
    """Strip Pydantic/FastMCP JSON-Schema boilerplate ('title', nullable anyOf, long descriptions)
    so MCP tool definitions stay compact for tight context windows (Groq 8K TPM / Ollama 8K).
    """
    if not isinstance(schema, Mapping):
        return schema

    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("title", "$schema", "examples", "additionalProperties"):
            continue
        if k == "default" and v is None:
            continue
        if k == "description" and isinstance(v, str):
            # Parameter names (path, content, old_text, new_text, command, args, cwd...) are self-explanatory;
            # dropping nested property descriptions saves ~1200+ tokens across MCP tool catalogs.
            if depth > 0:
                continue
            clean_d = " ".join(v.split())
            if len(clean_d) > 80:
                clean_d = clean_d[:77].rstrip() + "..."
            if clean_d:
                out[k] = clean_d
            continue
        if k == "anyOf" and isinstance(v, list):
            non_null = [
                item for item in v
                if not (isinstance(item, Mapping) and item.get("type") == "null" and len(item) == 1)
            ]
            if len(non_null) == 1 and isinstance(non_null[0], Mapping):
                merged = _compact_json_schema(non_null[0], depth=depth + 1)
                if isinstance(merged, dict):
                    for mk, mv in merged.items():
                        out.setdefault(mk, mv)
                continue
            out[k] = [_compact_json_schema(item, depth=depth + 1) for item in v]
            continue
        if k == "properties" and isinstance(v, Mapping):
            out[k] = {
                pk: _compact_json_schema(pv, depth=depth + 1)
                for pk, pv in v.items()
            }
            continue
        if k == "items" and isinstance(v, Mapping):
            out[k] = _compact_json_schema(v, depth=depth + 1)
            continue
        if isinstance(v, Mapping):
            out[k] = _compact_json_schema(v, depth=depth + 1)
        elif isinstance(v, list):
            out[k] = [_compact_json_schema(item, depth=depth + 1) for item in v]
        else:
            out[k] = v
    return out


def prepare_tool_catalog(
    allowed_tools: tuple[AllowedTool, ...],
    tool_descriptors: Mapping[str, ToolDescriptor],
    *,
    allow_ask_human: bool,
    allow_skill_learning: bool,
    allow_spawn_subagents: bool,
) -> tuple[list[AllowedTool], dict[str, ToolDescriptor], list[ToolDefinition], dict[str, ToolDescriptor]]:
    effective_allowed = list(allowed_tools)
    effective_descriptors = dict(tool_descriptors)

    if allow_ask_human:
        effective_descriptors[f"{ASK_HUMAN_TOOL_SLUG}.{ASK_HUMAN_OPERATION}"] = ASK_HUMAN_DESCRIPTOR
        effective_descriptors[ASK_HUMAN_DESCRIPTOR.advertised_name] = ASK_HUMAN_DESCRIPTOR
        if not any(at.tool == ASK_HUMAN_TOOL_SLUG for at in effective_allowed):
            effective_allowed.append(
                AllowedTool(tool=SpecId(ASK_HUMAN_TOOL_SLUG), operations=(ASK_HUMAN_OPERATION,))
            )

    if allow_skill_learning:
        effective_descriptors[f"{MEMORY_TOOL_SLUG}.{SAVE_SKILL_OPERATION}"] = SAVE_SKILL_DESCRIPTOR
        effective_descriptors[SAVE_SKILL_DESCRIPTOR.advertised_name] = SAVE_SKILL_DESCRIPTOR
        if not any(at.tool == MEMORY_TOOL_SLUG for at in effective_allowed):
            effective_allowed.append(
                AllowedTool(tool=SpecId(MEMORY_TOOL_SLUG), operations=(SAVE_SKILL_OPERATION,))
            )

    if allow_spawn_subagents:
        effective_descriptors[f"{ASK_HUMAN_TOOL_SLUG}.{SPAWN_SUBAGENTS_OPERATION}"] = SPAWN_SUBAGENTS_DESCRIPTOR
        effective_descriptors[SPAWN_SUBAGENTS_DESCRIPTOR.advertised_name] = SPAWN_SUBAGENTS_DESCRIPTOR
        existing_rt = next((at for at in effective_allowed if at.tool == ASK_HUMAN_TOOL_SLUG), None)
        if existing_rt is None:
            effective_allowed.append(
                AllowedTool(tool=SpecId(ASK_HUMAN_TOOL_SLUG), operations=(SPAWN_SUBAGENTS_OPERATION,))
            )
        elif SPAWN_SUBAGENTS_OPERATION not in existing_rt.operations:
            idx_rt = effective_allowed.index(existing_rt)
            effective_allowed[idx_rt] = AllowedTool(
                tool=SpecId(ASK_HUMAN_TOOL_SLUG),
                operations=(*existing_rt.operations, SPAWN_SUBAGENTS_OPERATION),
            )

    tools_def: list[ToolDefinition] = []
    reverse_lookup: dict[str, ToolDescriptor] = {}

    for at in effective_allowed:
        for op in at.operations:
            desc = (
                effective_descriptors.get(f"{at.tool}.{op}")
                or effective_descriptors.get(f"{at.tool}__{op}")
                or effective_descriptors.get(at.tool)
            )
            if desc is not None and desc.operation == op:
                adv_name = desc.advertised_name
                # Strip redundant multi-line Args: docstrings already encoded in JSON schema
                raw_desc = (desc.description or "").strip()
                first_para = raw_desc.split("\n\n", 1)[0].split("Args:", 1)[0].strip()
                compact_desc = " ".join(first_para.split())[:80]
                compact_params = _compact_json_schema(desc.parameters_schema)
                tools_def.append(
                    ToolDefinition(
                        name=adv_name,
                        description=compact_desc,
                        parameters=dict(compact_params) if isinstance(compact_params, Mapping) else dict(desc.parameters_schema),
                    )
                )
                reverse_lookup[adv_name] = desc

    return effective_allowed, effective_descriptors, tools_def, reverse_lookup


async def handle_save_skill(
    *,
    storage: Storage,
    id_generator: IdGenerator,
    key: NodeKey,
    agent_profile: str,
    workspace_dir: Path | None,
    args: Mapping[str, Any],
) -> str:
    sk_slug = str(args.get("slug", "learned_rule")).strip()
    sk_title = str(args.get("title", sk_slug)).strip()
    sk_rule = str(args.get("rule", "")).strip()
    now_sk = storage.clock.now()

    saved_rec = await storage.write(
        lambda tx: memory_repo.upsert_skill(
            tx.conn,
            skill_id=f"skill_{id_generator.payload_id()}",
            slug=sk_slug,
            title=sk_title,
            content=sk_rule,
            now=now_sk,
            workspace=workspace_dir,
            profile=agent_profile,
            source_run_id=str(key.run_id),
        )
    )
    if workspace_dir is not None:
        try:
            sk_dir = workspace_dir / ".agent_memory" / "skills"
            sk_dir.mkdir(parents=True, exist_ok=True)
            (sk_dir / f"{saved_rec.slug}.md").write_text(
                f"# {saved_rec.title}\n\n{saved_rec.content}\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    return json.dumps(
        {"status": "skill_saved", "slug": saved_rec.slug, "utility_score": saved_rec.utility_score},
        ensure_ascii=False,
    )