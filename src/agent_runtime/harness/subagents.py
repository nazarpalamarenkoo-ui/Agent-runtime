import asyncio
from collections.abc import Mapping
import json
from pathlib import Path
import re
from typing import Any

from agent_runtime.context.estimator import TokenEstimator
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import Actor, EventDraft, EventType
from agent_runtime.contracts.nodes import ApprovalPolicyMode, SchemaRef
from agent_runtime.contracts.runtime import NodeExecution, NodeKey
from agent_runtime.contracts.states import NodeStatus, NodeTrigger
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.harness.contracts import HarnessConfig
from agent_runtime.harness.policy import ToolPolicy
from agent_runtime.harness.tools import ToolDescriptor, ToolExecutor
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events, memory as memory_repo, nodes as nodes_repo
from agent_runtime.storage.transitions import apply_node_transition
from agent_runtime.storage.writer import TransactionContext
from agent_runtime.validation.schema_resolver import SchemaResolver


def audit_workspace_imports_and_docker(workspace_dir: Path | None) -> list[str]:
    if workspace_dir is None or not workspace_dir.is_dir():
        return []
    from agent_runtime.engine.executors.validator import _audit_specific_files_ast

    ignored = {".git", ".agent_memory", "node_modules", ".venv", "venv", "__pycache__"}
    py_files = [
        p.relative_to(workspace_dir).as_posix()
        for p in workspace_dir.rglob("*.py")
        if not any(part in ignored or part.startswith(".") for part in p.parts)
    ]
    return _audit_specific_files_ast(py_files, workspace_dir)


def classify_subagent_wave(spec_item: Mapping[str, Any]) -> int:
    combined = (
        f"{spec_item.get('id', '')} {spec_item.get('profile', '')} {spec_item.get('task_instructions', '')[:120]}"
    ).lower()
    if any(w in combined for w in ("qa", "test", "audit", "validator", "verify", "review")):
        return 4
    if any(w in combined for w in ("devops", "docker", "compose", "k8s", "ci_cd", "deploy", "infra")):
        return 3
    if any(w in combined for w in ("req", "db", "database", "schema", "model", "postgres", "sql")):
        return 1
    return 2


def _read_existing_foundation_files(workspace_dir: Path | None) -> dict[str, str]:
    snapshots: dict[str, str] = {}
    if workspace_dir is None or not workspace_dir.is_dir():
        return snapshots
    ignored_dirs = {
        "node_modules", ".venv", "venv", "env", "__pycache__",
        ".git", ".agent_memory", ".pytest_cache", "dist", "build", ".next",
    }
    total_chars = 0
    for p in sorted(workspace_dir.rglob("*")):
        if any(part in ignored_dirs or part.startswith(".") for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in (".py", ".sql"):
            rel = p.relative_to(workspace_dir).as_posix()
            if any(k in rel.lower() for k in ("model", "schema", "db", "database")):
                try:
                    chunk = p.read_text(encoding="utf-8", errors="replace")[:2000]
                    snapshots[rel] = chunk
                    total_chars += len(chunk)
                    if total_chars >= 6000:
                        break
                except Exception:
                    pass
    return snapshots


async def execute_spawn_subagents(
    *,
    llm_adapter: LLMAdapter,
    storage: Storage,
    id_generator: Any,
    schema_resolver: SchemaResolver | None,
    policy: ToolPolicy,
    config: HarnessConfig,
    estimator: TokenEstimator,
    workspace_dir: Path | None,
    subagent_tools_loader: Any,
    subagent_adapter_resolver: Any,
    parent_key: NodeKey,
    model: str,
    args: Mapping[str, Any],
    output_schema: SchemaRef | None,
    context_window: int,
    reserved_response_tokens: int,
    safety_margin_ratio: float,
    skills: tuple[str, ...],
    evidence: tuple[Any, ...],
    default_allowed_tools: tuple[AllowedTool, ...],
    default_descriptors: Mapping[str, ToolDescriptor],
    default_executor: ToolExecutor | None,
    operator_feedback: str | None = None,
) -> dict[str, Any]:
    from agent_runtime.harness.loop import AgentHarness

    raw_subagents = args.get("subagents")
    if not isinstance(raw_subagents, list) or not raw_subagents:
        return {"status": "error", "message": "No subagents provided in 'subagents' list."}

    shared_contract = str(args.get("shared_contract", "")).strip()
    default_sub_model = str(args.get("default_model") or model).strip()
    default_sub_provider = str(args.get("default_provider") or "").strip()
    default_sub_cred = str(args.get("default_credentials_ref") or "").strip()

    if operator_feedback and operator_feedback.strip():
        shared_contract = (
            f"{shared_contract}\n\n[HUMAN OPERATOR ADDITIONAL INSTRUCTIONS (MANDATORY)]:\n{operator_feedback.strip()}"
        ).strip()

    if args.get("review_stage") and operator_feedback and args.get("auto_route_subagents", True):
        from agent_runtime.engine.principal import select_subagents_for_feedback

        raw_subagents = await select_subagents_for_feedback(
            subagents=[dict(x) for x in raw_subagents if isinstance(x, Mapping)],
            operator_feedback=operator_feedback,
            llm_adapter=llm_adapter,
            model=model,
            context_window=context_window,
            reserved_response_tokens=reserved_response_tokens,
            safety_margin_ratio=safety_margin_ratio,
            workspace_dir=workspace_dir,
        )

    if subagent_tools_loader is not None:
        sub_allowed, sub_descriptors, sub_executor = await subagent_tools_loader()
    else:
        sub_allowed, sub_descriptors, sub_executor = default_allowed_tools, dict(default_descriptors), default_executor

    sub_cfg = HarnessConfig(
        max_steps=25,
        max_tool_calls=50,
        max_total_tokens=config.max_total_tokens,
        max_observation_bytes=config.max_observation_bytes,
        tool_timeout_seconds=config.tool_timeout_seconds,
        enforce_approval=config.enforce_approval,
        approval_mode=ApprovalPolicyMode.destructive_only,
        allow_ask_human=False,
        allow_skill_learning=config.allow_skill_learning,
        allow_spawn_subagents=False,
        include_action_ledger=True,
    )

    async def _run_single_subagent(
        idx: int,
        wave_num: int,
        spec_item: Mapping[str, Any],
        prior_results: dict[str, Any],
        wave_evidence: tuple[Any, ...],
    ) -> tuple[str, Any]:
        raw_id = str(spec_item.get("id") or f"subagent_{idx}")
        clean_id = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_id).strip("_")[:48]
        if not clean_id or not clean_id[0].isalpha():
            clean_id = f"sub_{clean_id or idx}"

        sub_key = NodeKey.of(parent_key.run_id, SpecId(clean_id), parent_key.iteration)

        def _create_subnode(tx: TransactionContext) -> None:
            existing = nodes_repo.get_node(tx.conn, sub_key)
            if existing is None:
                nodes_repo.insert_node_execution(
                    tx.conn,
                    NodeExecution(key=sub_key, status=NodeStatus.pending, attempt=1),
                )
                events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.node_created,
                        run_id=parent_key.run_id,
                        node_id=sub_key.node_id,
                        iteration=sub_key.iteration,
                        attempt=1,
                    ),
                    tx.now,
                )

        await storage.write(_create_subnode)
        await apply_node_transition(storage, sub_key, NodeTrigger.dependencies_satisfied, Actor.engine)
        await apply_node_transition(storage, sub_key, NodeTrigger.started, Actor.engine)

        merged_spec = dict(spec_item)
        if not merged_spec.get("model") and default_sub_model:
            merged_spec["model"] = default_sub_model
        if not merged_spec.get("provider") and default_sub_provider:
            merged_spec["provider"] = default_sub_provider
        if not merged_spec.get("credentials_ref") and default_sub_cred:
            merged_spec["credentials_ref"] = default_sub_cred

        if subagent_adapter_resolver is not None:
            sub_adapter, target_model = subagent_adapter_resolver(merged_spec, default_sub_model)
        else:
            sub_adapter, target_model = llm_adapter, str(merged_spec.get("model") or model)

        role_instr = str(spec_item.get("role_instructions", "You are a specialized developer sub-agent.")).strip()
        task_instr = str(spec_item.get("task_instructions", "Implement your assigned module.")).strip()

        if wave_num == 1:
            task_instr += (
                "\n\n[WAVE 1 FOUNDATION RULE]: If you create SQLAlchemy 'models.py' or database modules, "
                "you MUST also define and export `engine = create_engine(...)`, "
                "`SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)`, and `Base = declarative_base()` "
                "inside `models.py` so downstream backend and worker modules can import `SessionLocal` and `Base` directly from `.models`!"
            )
        elif wave_num == 2:
            task_instr += (
                "\n\n[WAVE 2 INTEGRATION RULE]: Check `existing_foundation_files` in <previous_node_data> to see the exact classes "
                "and symbols exported by `models.py` / `schemas.py`. Only import symbols that actually exist in those files (or add missing symbols to them using `fs__patch`)."
            )
        elif wave_num == 3:
            task_instr += (
                "\n\n[WAVE 3 DEVOPS & DOCKERFILE RULE]: You MUST create BOTH `docker-compose.yml` AND the actual `Dockerfile` "
                "(and `requirements.txt` if needed) for every service that uses `build:` (e.g. `Dockerfile` or `backend/Dockerfile`, `worker/Dockerfile`) using `fs__write_file`!"
            )
        elif wave_num == 4:
            audit_issues = audit_workspace_imports_and_docker(workspace_dir)
            if audit_issues:
                issues_str = "\n".join(f"- {iss}" for iss in audit_issues)
                task_instr += (
                    f"\n\n[CRITICAL AST & DOCKER AUDIT ERRORS DETECTED IN WORKSPACE]:\n{issues_str}\n"
                    "Before finishing, you MUST fix these broken imports/missing symbols (e.g. add `SessionLocal` to `models.py` "
                    "or create missing `Dockerfile`s) using `fs__read` and `fs__write_file` / `fs__patch`, and then write your test file!"
                )

        if operator_feedback and operator_feedback.strip():
            task_instr += f"\n\n[Operator Additional Requirement]: {operator_feedback.strip()}"

        prof_slug = str(spec_item.get("profile") or clean_id).strip()

        sys_parts = [f"Profile: {prof_slug}", role_instr]
        if schema_resolver and output_schema:
            schema_dict = schema_resolver.resolve(output_schema)
            schema_canonical = json.dumps(schema_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            sys_parts.append(
                f"OUTPUT SCHEMA:\n{schema_canonical}\n"
                "Provide your final completion strictly as raw text starting with '{' and ending with '}' matching the schema."
            )

        sub_harness = AgentHarness(
            llm_adapter=sub_adapter,
            storage=storage,
            id_generator=id_generator,
            schema_resolver=schema_resolver,
            policy=policy,
            config=sub_cfg,
            estimator=estimator,
            workspace_dir=workspace_dir,
        )

        sub_input: dict[str, Any] = {
            "spawned_by": str(parent_key.node_id),
            "execution_wave": wave_num,
        }
        if shared_contract:
            sub_input["shared_contract"] = shared_contract
        if prior_results:
            sub_input["prior_wave_results"] = prior_results
        if wave_num >= 2:
            foundation_files = _read_existing_foundation_files(workspace_dir)
            if foundation_files:
                sub_input["existing_foundation_files"] = foundation_files

        try:
            sub_out = await sub_harness.run(
                key=sub_key,
                attempt=1,
                model=target_model,
                system_prompt="\n\n".join(sys_parts),
                user_prompt=task_instr,
                allowed_tools=sub_allowed,
                tool_descriptors=sub_descriptors,
                tool_executor=sub_executor,
                output_schema=output_schema,
                context_window=max(context_window, 32768),
                reserved_response_tokens=max(reserved_response_tokens, 4096),
                safety_margin_ratio=safety_margin_ratio,
                skills=skills,
                node_input=sub_input,
                evidence=wave_evidence,
                agent_profile=prof_slug,
            )
            await apply_node_transition(
                storage,
                sub_key,
                NodeTrigger.succeeded,
                Actor.engine,
                output=sub_out,
            )
            return clean_id, sub_out
        except Exception as exc:
            err_obj = (
                exc.error
                if isinstance(exc, NodeExecutionError)
                else StructuredError.create(code=ErrorCode.internal_error, message=str(exc))
            )
            await apply_node_transition(
                storage,
                sub_key,
                NodeTrigger.fatal_error,
                Actor.engine,
                error=err_obj,
            )
            return clean_id, {"status": "failed", "error": err_obj.message}

    results_map: dict[str, Any] = {}
    all_created_files: list[str] = []

    waves: dict[int, list[tuple[int, Mapping[str, Any]]]] = {1: [], 2: [], 3: [], 4: []}
    for idx, item in enumerate(raw_subagents, start=1):
        if isinstance(item, Mapping):
            waves[classify_subagent_wave(item)].append((idx, item))

    for wave_num in (1, 2, 3, 4):
        wave_items = waves[wave_num]
        if not wave_items:
            continue
        wave_evidence = evidence
        if workspace_dir is not None and wave_num >= 2:
            fresh_map_items = memory_repo.build_cached_context_evidence([], workspace_dir=workspace_dir)
            seen_ev_ids = {e.id for e in fresh_map_items}
            wave_evidence = tuple(fresh_map_items) + tuple(e for e in evidence if e.id not in seen_ev_ids)

        wave_tasks = [
            _run_single_subagent(idx, wave_num, item, dict(results_map), wave_evidence)
            for idx, item in wave_items
        ]
        completed_pairs = await asyncio.gather(*wave_tasks)
        for cid, out in completed_pairs:
            results_map[cid] = out
            if isinstance(out, Mapping) and isinstance(out.get("created_files"), list):
                all_created_files.extend(str(f) for f in out["created_files"])

    return {
        "status": "subagents_completed",
        "spawned_nodes": list(results_map.keys()),
        "created_files": list(dict.fromkeys(all_created_files)),
        "results": results_map,
    }