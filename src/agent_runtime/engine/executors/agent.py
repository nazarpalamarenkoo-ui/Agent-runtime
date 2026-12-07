from collections.abc import Mapping
import json
from pathlib import Path
import re
from typing import Any

from agent_runtime.common.clock import Clock
from agent_runtime.common.ids import IdGenerator
from agent_runtime.common.project_state import PROJECT_MANIFEST_FILENAME, load_or_detect_project_manifest
from agent_runtime.context import HeuristicTokenEstimator
from agent_runtime.context.contracts import EvidenceItem
from agent_runtime.contracts.agent import AllowedTool, LLMProfile
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import AgentNode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.harness.contracts import ApprovalRequiredError, HarnessConfig
from agent_runtime.harness.loop import AgentHarness
from agent_runtime.harness.output_guard import extract_expected_files_from_prompt
from agent_runtime.harness.hooks import matching_task_hook_instructions, render_task_hook_context
from agent_runtime.harness.reports import sync_project_status_checklist, write_node_execution_report
from agent_runtime.harness.tools import ToolDescriptor, ToolExecutor
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.llm.capabilities import resolve_model_capabilities
from agent_runtime.llm.contracts import LLMError, LLMRequest
from agent_runtime.llm.router import FallbackCandidate, FallbackLLMAdapter
from agent_runtime.mcp.catalog import McpCatalogError, build_agent_tool_registry
from agent_runtime.mcp.contracts import get_effective_recipe_docs
from agent_runtime.mcp.executor import McpToolExecutor
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.mcp.session import McpSessionError
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import memory as memory_repo
from agent_runtime.validation.schema_resolver import SchemaResolver

PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "mistral": "https://api.mistral.ai/v1",
    "cerebras": "https://api.cerebras.ai/v1",
}


def _unsuccessful_agent_result_reason(result: Any) -> str | None:
    """Do not mark an agent node green when its structured result says it failed."""
    if not isinstance(result, Mapping):
        return None
    status = str(result.get("status") or "").strip().casefold()
    verdict = str(result.get("verdict") or "").strip().casefold()
    valid = result.get("valid")
    if status not in {"failed", "error"} and verdict not in {"fail", "failed"} and valid is not False:
        return None
    details = "; ".join(
        f"{key}={str(result[key])[:500]!r}"
        for key in ("status", "verdict", "valid", "summary", "feedback")
        if key in result
    )
    return f"Agent returned an unsuccessful structured result: {details or 'status indicates failure'}"


def _render_mcp_tools_guide(
    allowed_tools: tuple[AllowedTool, ...],
    mcp_manager: McpSessionManager | None,
) -> str:
    if not allowed_tools or mcp_manager is None:
        return ""

    # Keep guide ultra-compact (~80-150 tokens): full operation schemas are already sent in the
    # native `tools` JSON payload, so duplicating per-op hints/examples wastes ~1500-2500 tokens/step.
    lines: list[str] = []
    for at in allowed_tools:
        res_rec = mcp_manager.recipes.get(at.tool)
        if res_rec is None:
            continue
        rec = res_rec.recipe
        docs = get_effective_recipe_docs(rec)
        desc = " ".join(str(docs.get("description") or "").split())[:90]
        suffix = f" — {desc}" if desc else ""
        lines.append(f"- `{at.tool}` (cwd={rec.working_dir.value}, {len(at.operations)} ops){suffix}")

    if not lines:
        return ""
    return "<mcp_tools_guide>\n" + "\n".join(lines) + "\n</mcp_tools_guide>"


class AgentExecutor:
    def __init__(
        self,
        spec: PipelineSpec,
        node_spec: AgentNode,
        llm_adapter: LLMAdapter,
        storage: Storage,
        id_generator: IdGenerator,
        clock: Clock,
        schema_resolver: SchemaResolver | None = None,
        tool_descriptors: Mapping[str, ToolDescriptor] | None = None,
        tool_executor: ToolExecutor | None = None,
        mcp_manager: McpSessionManager | None = None,
        workspace_dir: Path | None = None,
        adapter_factory: Any = None,
    ) -> None:
        self.spec = spec
        self.node_spec = node_spec
        self.llm_adapter = llm_adapter
        self.storage = storage
        self.id_generator = id_generator
        self.clock = clock
        self.schema_resolver = schema_resolver
        self.tool_descriptors = tool_descriptors or {}
        self.tool_executor = tool_executor
        self.mcp_manager = mcp_manager
        self.workspace_dir = workspace_dir
        self.adapter_factory = adapter_factory

    async def _load_tools_for_allowed(
        self,
        run_id: Any,
        owner_id: str,
        allowed_tools: tuple[AllowedTool, ...],
    ) -> tuple[dict[str, ToolDescriptor], ToolExecutor | None]:
        descriptors = dict(self.tool_descriptors)
        executor = self.tool_executor
        manager = self.mcp_manager
        ws_dir = self.workspace_dir

        if manager is not None and allowed_tools:
            recipe_map = {k: v.recipe for k, v in manager.recipes.items()}
            if executor is None:
                executor_fn = lambda tool_slug: manager.get_or_create_session(
                    run_id,
                    tool_slug,
                    workspace_dir=ws_dir,
                )
                executor = McpToolExecutor(executor_fn, recipe_map)

            server_tools_map: dict[str, list[Any]] = {}
            for at in allowed_tools:
                session = await manager.get_or_create_session(
                    run_id,
                    at.tool,
                    workspace_dir=ws_dir,
                )
                tools_res = await session.list_tools()
                server_tools_map[at.tool] = (
                    tools_res if isinstance(tools_res, list) else getattr(tools_res, "tools", [])
                )

            registry = build_agent_tool_registry(
                agent_id=owner_id,
                allowed_tools=allowed_tools,
                recipe_map=recipe_map,
                server_tools_map=server_tools_map,
            )
            descriptors.update(registry.descriptors)

        return descriptors, executor

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        agent = next((a for a in self.spec.agents if a.id == self.node_spec.agent_id), None)
        if agent is None:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"Agent '{self.node_spec.agent_id}' not found in spec",
                )
            )

        effective_profile_id = self.spec.effective_llm_profile_id(agent)
        llm_profile = self.spec.llm_profiles.get(effective_profile_id) if effective_profile_id else None
        if llm_profile is None:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"LLM profile '{effective_profile_id}' not found for agent '{agent.id}'",
                )
            )

        manager = self.mcp_manager
        ws_dir = self.workspace_dir
        runtime_home = manager.storage_home if manager is not None else None

        try:
            effective_descriptors, effective_executor = await self._load_tools_for_allowed(
                key.run_id,
                agent.id,
                agent.allowed_tools,
            )
        except McpCatalogError as cerr:
            raise NodeExecutionError(cerr.error) from cerr
        except McpSessionError as serr:
            raise NodeExecutionError(serr.error) from serr
        except Exception as exc:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"Failed initializing MCP tools for agent '{agent.id}': {exc}",
                )
            ) from exc

        async def _load_subagent_fs_tools() -> tuple[tuple[AllowedTool, ...], dict[str, ToolDescriptor], ToolExecutor | None]:
            if manager is None or "fs" not in manager.recipes:
                return agent.allowed_tools, effective_descriptors, effective_executor
            fs_rec = manager.recipes["fs"].recipe
            fs_allowed = (AllowedTool(tool=SpecId("fs"), operations=tuple(fs_rec.operations.keys())),)
            sub_desc, sub_exec = await self._load_tools_for_allowed(key.run_id, "spawned_subagent", fs_allowed)
            return fs_allowed, sub_desc, sub_exec

        def _resolve_subagent_adapter(
            spec_item: Mapping[str, Any],
            default_provider_model: str,
        ) -> tuple[LLMAdapter, str]:
            req_model = str(spec_item.get("model") or "").strip() or default_provider_model
            req_prov = str(spec_item.get("provider") or "").strip().lower()
            req_cred = str(spec_item.get("credentials_ref") or "").strip()

            if not req_prov:
                if "gemini" in req_model.lower() or "gemma" in req_model.lower():
                    req_prov = "gemini"
                elif "codestral" in req_model.lower() or "mistral" in req_model.lower():
                    req_prov = "mistral"
                else:
                    req_prov = llm_profile.provider.lower()

            if self.adapter_factory is None:
                return self.llm_adapter, req_model

            if not req_cred:
                for p_obj in self.spec.llm_profiles.values():
                    if p_obj.provider.lower() == req_prov:
                        req_cred = str(p_obj.credentials_ref)
                        break

            if not req_cred:
                sec_store = getattr(self.adapter_factory, "secret_store", None)
                target_host = PROVIDER_DEFAULT_URLS.get(req_prov, "")
                if sec_store is not None and target_host and runtime_home is not None:
                    idx_path = runtime_home / "secrets_index.json"
                    if idx_path.is_file():
                        try:
                            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                            for c_name, hosts_list in idx_data.items():
                                if any(h in target_host for h in hosts_list):
                                    req_cred = c_name
                                    break
                        except Exception:
                            pass

            if not req_cred:
                req_cred = str(llm_profile.credentials_ref)

            try:
                sub_prof = LLMProfile(
                    provider=SpecId(req_prov),
                    model=req_model,
                    credentials_ref=SpecId(req_cred),
                    base_url=PROVIDER_DEFAULT_URLS.get(req_prov),
                    context_window=32768,
                    reserved_response_tokens=4096,
                )
                return self.adapter_factory(sub_prof), req_model
            except Exception:
                return self.llm_adapter, req_model

        node_cfg = self.node_spec.config
        allow_spawn = bool(node_cfg.allow_spawn_subagents)

        all_pipeline_files: list[str] = []
        for n_item in self.spec.nodes:
            if isinstance(n_item, AgentNode):
                for ef in extract_expected_files_from_prompt(n_item.config.task_instructions):
                    if ef not in all_pipeline_files:
                        all_pipeline_files.append(ef)

        sys_sections = [f"Profile: {agent.profile}"]
        if ws_dir is not None and (ws_dir / PROJECT_MANIFEST_FILENAME).is_file():
            try:
                pm = load_or_detect_project_manifest(ws_dir)
                sys_sections.append(
                    "PROJECT / RUNTIME MANIFEST (.agent_project.json):\n"
                    f"{json.dumps(pm.model_dump(mode='json'), ensure_ascii=False)}"
                )
            except Exception:
                pass
        if ws_dir is not None and (ws_dir / "contract.json").is_file():
            try:
                raw_contract = (ws_dir / "contract.json").read_text(encoding="utf-8", errors="replace").strip()
                if raw_contract:
                    sys_sections.append(
                        "MANDATORY SHARED CONTRACT (contract.json — SINGLE SOURCE OF TRUTH):\n"
                        "You MUST use the EXACT file paths, table names, column names, JSON request/response field names, "
                        "API endpoint URLs, WebSocket event types, and DOM IDs defined in this contract. "
                        "NEVER invent different field names or URLs:\n"
                        f"```json\n{raw_contract[:6000]}\n```"
                    )
            except OSError:
                pass
        elif getattr(node_cfg, "is_planner", False) and ws_dir is not None:
            files_manifest_str = json.dumps(all_pipeline_files, indent=2, ensure_ascii=False)
            sys_sections.append(
                "ARCHITECT & SPECIFICATION GUIDELINES:\n"
                "Design a clean, minimal, consistent specification matching the user's exact request (do not invent unrelated features).\n"
                + (f"Assigned pipeline files:\n{files_manifest_str}\n" if all_pipeline_files else "")
                + "Write clear, unambiguous file paths, data schemas, and API contracts."
            )
        if agent.role_instructions:
            sys_sections.append(agent.role_instructions.strip())

        mcp_guide_block = _render_mcp_tools_guide(agent.allowed_tools, manager)
        if mcp_guide_block:
            sys_sections.append(mcp_guide_block)
        if any(str(tool.tool) == "web" for tool in agent.allowed_tools):
            sys_sections.append(
                "BROWSER ACTION CHECKS: For an interactive search, call web__browser_act once with "
                "action='search' and the exact query in text; do not simulate search as a plan or rely on guessed element ids. "
                "Wait for its tool result, verify search_action.field_filled, search_action.submitted, and visible result links, "
                "then click only a result whose returned href has the requested destination. After every click, verify the new URL/title "
                "in the returned snapshot. If a tool result does not confirm an action, report it as not performed."
            )

        if self.schema_resolver and self.node_spec.output_schema:
            try:
                schema_dict = self.schema_resolver.resolve(self.node_spec.output_schema)
                schema_canonical = json.dumps(schema_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                has_write_tool = any(
                    k in effective_descriptors
                    for k in ("fs.write_file", "fs__write_file", "fs.patch", "fs__patch", "fs.edit_lines", "fs__edit_lines")
                )
                if has_write_tool:
                    sys_sections.append(
                        "ENGINEERING WORKFLOW:\n"
                        "1. Inspect the workspace structure (`fs__list_dir`) and read any relevant files (`fs__read`, `fs__read_range`, `fs__grep`) before editing.\n"
                        "2. Write complete, working code without placeholders or empty stubs. Use `fs__write_file` for new files and `fs__patch` or `fs__edit_lines` for targeted edits.\n"
                        "3. After writing or editing code, run real verification commands via `fs__run_check` (e.g. `pytest`, `python`, `tsc`, `npm`) and fix any errors until checks pass.\n"
                        "4. Never claim files in `created_files` unless they actually exist on disk."
                    )
                sys_sections.append(
                    f"OUTPUT SCHEMA:\n{schema_canonical}\n"
                    "ONLY AFTER all tool calls and verifications are finished, respond strictly with raw JSON adhering to this schema."
                )
                if allow_spawn:
                    sys_sections.append(
                        "DYNAMIC TEAM SPAWNING & HITL:\n"
                        "If this task requires multiple specialists or human architecture approval before coding, "
                        "you MUST call the tool 'runtime__spawn_subagents' (passing 'reason', 'shared_contract', and 'subagents' list). "
                        "Do NOT output a final JSON with status='awaiting_approval' instead of calling the tool."
                    )
            except Exception as e:
                raise NodeExecutionError(
                    StructuredError.create(code=ErrorCode.internal_error, message=f"Failed resolving output schema: {e}")
                )

        system_prompt = "\n\n".join(sys_sections)
        raw_orig_task = (
            self.node_spec.config.task_instructions.strip()
            or "Process input and produce structured output matching the schema."
        )
        if isinstance(input_data, Mapping) and input_data.get("missing_upstream_requests"):
            reqs_json = json.dumps(input_data["missing_upstream_requests"], ensure_ascii=False, indent=2)
            task_prompt = (
                "[UPSTREAM STEP-BACK REQUEST — ADD MISSING FUNCTIONS/METHODS WITHOUT REWRITING]:\n"
                "A downstream agent needs the following symbol(s)/method(s) added to your file(s):\n"
                f"{reqs_json}\n\n"
                "[STRICT RULES]:\n"
                "1. Use 'fs__read_outline' and 'fs__read_range' on the target file(s).\n"
                "2. Add the requested function(s)/method(s)/type(s) with complete working logic using 'fs__patch' (NEVER erase existing code!).\n"
                "3. Return JSON with status='completed' and the updated file(s) in 'created_files'."
            )
        elif isinstance(input_data, Mapping) and (
            input_data.get("principal_instructions") or input_data.get("user_feedback")
        ):
            p_instr = str(input_data.get("principal_instructions") or "").strip()
            u_fb = str(input_data.get("user_feedback") or "").strip()
            orig_hint = " ".join(raw_orig_task.splitlines())[:250]
            has_fs_for_edit = any(str(item.tool) == "fs" for item in agent.allowed_tools)
            if has_fs_for_edit:
                task_prompt = (
                    "[INCREMENTAL EDIT — preserve unrelated working files]:\n"
                    f"{p_instr}\n"
                    + (f"\n[USER FEEDBACK]:\n{u_fb}\n" if u_fb else "")
                    + "\nUse only available tools. Make focused edits and preserve unrelated working behavior.\n\n"
                    + f"[Original Node Scope Summary]: {orig_hint}"
                )
            else:
                task_prompt = (
                    f"[REVIEW / CONTINUATION INSTRUCTIONS]:\n{p_instr}\n"
                    + (f"\n[USER FEEDBACK]:\n{u_fb}\n" if u_fb else "")
                    + f"\n[Original Node Scope Summary]: {orig_hint}"
                )
        elif key.iteration > 1 and isinstance(input_data, Mapping) and input_data.get("feedback"):
            fb_text = str(input_data["feedback"]).strip()
            task_prompt = (
                f"[ITERATION {key.iteration} — FIX ONLY THESE VALIDATION ERRORS]:\n"
                f"{fb_text}\n\n"
                "[RULE]: Read the broken file(s) with 'fs__read' and fix them with 'fs__patch' or 'fs__write_file'. "
                "Do NOT rewrite unrelated files that already passed.\n\n"
                f"[ORIGINAL NODE INSTRUCTIONS]:\n{raw_orig_task}"
            )
        else:
            task_prompt = raw_orig_task

        task_input_hint = ""
        if isinstance(input_data, Mapping):
            task_input_hint = str(input_data.get("initial_task") or input_data.get("task") or input_data.get("prompt") or "")
        hook_context = render_task_hook_context(
            matching_task_hook_instructions(ws_dir, f"{task_input_hint}\n{raw_orig_task}\n{task_prompt}")
        )
        if hook_context:
            task_prompt = f"{hook_context}\n\n{task_prompt}"

        knowledge_mode = str(agent.knowledge.mode)
        has_workspace_tools = any(str(item.tool) == "fs" for item in agent.allowed_tools)
        include_workspace_memory = knowledge_mode == "required" or (
            knowledge_mode == "auto" and has_workspace_tools
        )

        if include_workspace_memory and ws_dir is not None and not (ws_dir / ".agent_memory" / "CODE_NOTES.md").is_file():
            try:
                memory_repo.update_workspace_code_notes(ws_dir)
            except Exception:
                pass

        def _load_memory_and_skills(conn) -> tuple[tuple[str, ...], list[memory_repo.ProjectEpisodeRecord]]:
            sk_texts = memory_repo.load_skill_texts_for_agent(
                conn,
                declared_skills=agent.skills,
                agent_profile=agent.profile,
                workspace_dir=ws_dir,
                runtime_home=runtime_home,
                include_shared=include_workspace_memory,
            )
            eps = (
                memory_repo.list_episodes(conn, workspace=ws_dir, limit=50)
                if include_workspace_memory and ws_dir is not None
                else []
            )
            return sk_texts, eps

        resolved_skills, past_episodes = await self.storage.read(_load_memory_and_skills)
        # Failed runs often contain stale blockers that contradict the current
        # upstream node results. Keep them in the memory UI, but do not inject
        # them as evidence into a fresh agent turn by default.
        past_episodes = [ep for ep in past_episodes if ep.outcome_status == "succeeded"]
        past_episodes = memory_repo.select_relevant_episodes(
            past_episodes,
            f"{task_input_hint}\n{raw_orig_task}",
            limit=3,
        )
        cached_evidence = (
            memory_repo.build_cached_context_evidence(
                past_episodes,
                workspace_dir=ws_dir if include_workspace_memory else None,
            )
            if (past_episodes or (include_workspace_memory and ws_dir is not None))
            else ()
        )

        primary_caps = resolve_model_capabilities(
            provider=str(llm_profile.provider),
            model=llm_profile.model,
            base_url=str(llm_profile.base_url or ""),
            context_window=int(llm_profile.context_window),
            reserved_response_tokens=int(llm_profile.reserved_response_tokens),
        )
        effective_adapter: LLMAdapter = self.llm_adapter
        combined_fb_ids: list[str] = []
        for pid in (
            *getattr(llm_profile, "fallback_profiles", ()),
            *getattr(agent, "fallback_llm_profiles", ()),
        ):
            if pid and pid not in combined_fb_ids and pid != effective_profile_id:
                combined_fb_ids.append(pid)
        if combined_fb_ids and self.adapter_factory is not None:
            candidates: list[FallbackCandidate] = [
                FallbackCandidate(
                    profile_id=str(effective_profile_id),
                    model=llm_profile.model,
                    adapter=self.llm_adapter,
                    context_window=primary_caps.effective_context_window,
                    reserved_response_tokens=primary_caps.effective_reserved_tokens,
                )
            ]
            for fb_pid in combined_fb_ids:
                fb_prof = self.spec.llm_profiles.get(fb_pid)
                if fb_prof is not None:
                    try:
                        fb_caps = resolve_model_capabilities(
                            provider=str(fb_prof.provider),
                            model=fb_prof.model,
                            base_url=str(fb_prof.base_url or ""),
                            context_window=int(fb_prof.context_window),
                            reserved_response_tokens=int(fb_prof.reserved_response_tokens),
                        )
                        candidates.append(
                            FallbackCandidate(
                                profile_id=str(fb_pid),
                                model=fb_prof.model,
                                adapter=self.adapter_factory(fb_prof),
                                context_window=fb_caps.effective_context_window,
                                reserved_response_tokens=fb_caps.effective_reserved_tokens,
                            )
                        )
                    except Exception:
                        pass
            if len(candidates) > 1:
                effective_adapter = FallbackLLMAdapter(candidates)

        effective_token_budget = int(node_cfg.max_total_tokens)

        harness_cfg = HarnessConfig(
            max_steps=max(int(node_cfg.max_iterations), 6) if allow_spawn else int(node_cfg.max_iterations),
            max_tool_calls=int(node_cfg.max_tool_calls),
            max_total_tokens=effective_token_budget,
            max_observation_bytes=int(node_cfg.max_observation_bytes),
            tool_timeout_seconds=float(node_cfg.tool_timeout_seconds),
            enforce_approval=True,
            approval_mode=node_cfg.approval_mode,
            allow_ask_human=bool(node_cfg.allow_ask_human),
            allow_skill_learning=bool(node_cfg.allow_skill_learning),
            allow_spawn_subagents=allow_spawn,
        )

        overhead = getattr(llm_profile, "tool_overhead", 200)
        estimator = HeuristicTokenEstimator(
            bytes_per_token=float(llm_profile.bytes_per_token),
            tool_overhead=int(overhead),
        )

        harness = AgentHarness(
            llm_adapter=effective_adapter,
            storage=self.storage,
            id_generator=self.id_generator,
            schema_resolver=self.schema_resolver,
            config=harness_cfg,
            estimator=estimator,
            workspace_dir=ws_dir,
            subagent_tools_loader=_load_subagent_fs_tools,
            subagent_adapter_resolver=_resolve_subagent_adapter,
        )

        eff_ctx_window = primary_caps.effective_context_window
        eff_reserved = primary_caps.effective_reserved_tokens

        try:
            result = await harness.run(
                key=key,
                attempt=attempt,
                model=llm_profile.model,
                system_prompt=system_prompt,
                user_prompt=task_prompt,
                allowed_tools=agent.allowed_tools,
                tool_descriptors=effective_descriptors,
                tool_executor=effective_executor,
                output_schema=self.node_spec.output_schema,
                context_window=eff_ctx_window,
                reserved_response_tokens=eff_reserved,
                safety_margin_ratio=llm_profile.safety_margin_ratio,
                skills=resolved_skills,
                node_input=input_data,
                evidence=cached_evidence,
                agent_profile=agent.profile,
            )
            failure_reason = _unsuccessful_agent_result_reason(result)
            if failure_reason:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.tool_failed,
                        message=failure_reason[:500],
                        details={"agent_result": {
                            key: (
                                [str(item)[:300] for item in value[:5]]
                                if key == "errors" and isinstance(value, list)
                                else str(value)[:1000]
                                if isinstance(value, str)
                                else value
                            )
                            for key in ("status", "verdict", "valid", "summary", "feedback", "errors")
                            if (value := result.get(key)) is not None
                        }},
                    )
                )
        except ApprovalRequiredError:
            raise
        except Exception as exec_exc:
            await write_node_execution_report(
                storage=self.storage,
                workspace_dir=ws_dir,
                key=key,
                attempt=attempt,
                status="failed",
                error_message=str(exec_exc),
            )
            raise

        await write_node_execution_report(
            storage=self.storage,
            workspace_dir=ws_dir,
            key=key,
            attempt=attempt,
            status="succeeded",
            result_output=result,
        )
        created_list = (
            [str(x) for x in result.get("created_files", []) if isinstance(x, str)]
            if isinstance(result, Mapping) and isinstance(result.get("created_files"), list)
            else []
        )
        if ws_dir is not None and all_pipeline_files:
            contract_p = ws_dir / "contract.json"
            if contract_p.is_file():
                try:
                    c_obj = json.loads(contract_p.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(c_obj, dict):
                        cur_f = [str(x).strip().lstrip("./") for x in (c_obj.get("files") or []) if isinstance(x, str)]
                        merged_f = list(dict.fromkeys([*cur_f, *all_pipeline_files]))
                        if len(merged_f) != len(cur_f):
                            c_obj["files"] = merged_f
                            contract_p.write_text(json.dumps(c_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                except Exception:
                    pass
            status_p = ws_dir / "PROJECT_STATUS.md"
            if getattr(node_cfg, "is_planner", False) and not status_p.is_file():
                try:
                    chk_lines = ["# Project Implementation Status Checklist\n"] + [
                        f"- [ ] `{fp}`" for fp in all_pipeline_files
                    ]
                    status_p.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
                except Exception:
                    pass
        sync_project_status_checklist(ws_dir, created_list)

        if ws_dir is not None:
            try:
                memory_repo.update_workspace_code_notes(ws_dir)
            except Exception:
                pass

        if key.iteration > 1 and isinstance(input_data, Mapping):
            feedback_val = input_data.get("feedback") or input_data.get("validation_errors")
            if feedback_val:
                fb_str = (
                    json.dumps(feedback_val, ensure_ascii=False)
                    if not isinstance(feedback_val, str)
                    else feedback_val
                )
                slug = f"auto_lesson_{agent.profile}_{key.node_id}"[:64]
                rule_text = (
                    f"When executing '{key.node_id}' (profile '{agent.profile}'), avoid this prior review/validation issue: "
                    f"{fb_str[:600]}"
                )
                if ws_dir is not None:
                    try:
                        sk_dir = ws_dir / ".agent_memory" / "skills"
                        sk_dir.mkdir(parents=True, exist_ok=True)
                        (sk_dir / f"{slug}.md").write_text(
                            f"# Auto-learned rule from {key.node_id}\n\n{rule_text}\n",
                            encoding="utf-8",
                        )
                    except OSError:
                        pass

                await self.storage.write(
                    lambda tx: memory_repo.upsert_skill(
                        tx.conn,
                        skill_id=f"skill_{self.id_generator.payload_id()}",
                        slug=slug,
                        title=f"Auto-learned rule from {key.node_id} review loop",
                        content=rule_text,
                        now=self.clock.now(),
                        workspace=ws_dir,
                        profile=agent.profile,
                        source_run_id=str(key.run_id),
                    )
                )

        return result
