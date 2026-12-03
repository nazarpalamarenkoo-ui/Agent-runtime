from collections.abc import Mapping, Sequence
from datetime import timedelta
import json
import logging
from pathlib import Path
import re
from typing import Any

from pydantic import Field

from agent_runtime.common.ids import IdGenerator, RunId
from agent_runtime.common.redaction import redact_json_data, redact_sensitive_text
from agent_runtime.context.contracts import ContextBudgetConfig
from agent_runtime.context.estimator import HeuristicTokenEstimator
from agent_runtime.context.manager import compile_context
from agent_runtime.contracts.agent import AgentInstanceSpec, LLMProfile
from agent_runtime.contracts.base import SpecId, StrictModel
from agent_runtime.contracts.events import EventDraft, EventType
from agent_runtime.contracts.nodes import AgentNode
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.runtime import NodeExecution, NodeKey
from agent_runtime.engine.executors.factory import AdapterFactory
from agent_runtime.harness.react import extract_json_payload, extract_thought
from agent_runtime.harness.reports import load_recent_reports_summary
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.llm.contracts import LLMRequest
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events, payloads
from agent_runtime.validation.json_io import loads_strict

logger = logging.getLogger(__name__)

_PLANNER_KEYWORDS = ("principal", "planner", "orchestrator", "architect", "lead", "manager", "router")
_IGNORED_WS_DIRS = frozenset({".git", ".agent_memory", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"})


class SkillProposal(StrictModel):
    slug: SpecId
    title: str = Field(min_length=1, max_length=160)
    content: str = Field(min_length=1, max_length=1200)
    profile: str = ""


class ToolGrant(StrictModel):
    node_id: SpecId
    tools: tuple[SpecId, ...] = ()


class RoutingTarget(StrictModel):
    node_id: SpecId
    instructions: str = Field(min_length=1)


class PrincipalRoutingPlan(StrictModel):
    reasoning: str = ""
    targets: tuple[RoutingTarget, ...] = ()
    new_skills: tuple[SkillProposal, ...] = ()
    grant_tools: tuple[ToolGrant, ...] = ()


def find_planner_agent_node(spec: PipelineSpec) -> tuple[AgentNode | None, AgentInstanceSpec | None]:
    agent_map = {a.id: a for a in spec.agents}
    agent_nodes = [n for n in spec.nodes if isinstance(n, AgentNode)]
    if not agent_nodes:
        return None, None

    for n in agent_nodes:
        if n.config.is_planner:
            return n, agent_map.get(n.agent_id)

    for n in agent_nodes:
        ag = agent_map.get(n.agent_id)
        haystack = f"{n.id} {ag.profile if ag else ''}".lower()
        if any(k in haystack for k in _PLANNER_KEYWORDS):
            return n, ag

    for n in agent_nodes:
        if n.config.allow_spawn_subagents:
            return n, agent_map.get(n.agent_id)

    first = agent_nodes[0]
    return first, agent_map.get(first.agent_id)


def _list_workspace_files_preview(workspace_dir: Path | None, limit: int = 80) -> list[str]:
    if workspace_dir is None or not workspace_dir.is_dir():
        return []
    files: list[str] = []
    try:
        for p in sorted(workspace_dir.rglob("*")):
            if any(part in _IGNORED_WS_DIRS or part.startswith(".") for part in p.parts):
                continue
            if p.is_file():
                files.append(p.relative_to(workspace_dir).as_posix())
                if len(files) >= limit:
                    break
    except OSError:
        pass
    return files


def _fallback_route(
    user_feedback: str,
    candidate_nodes: list[dict[str, Any]],
    planner_node_id: str | None,
) -> PrincipalRoutingPlan:
    fb_low = user_feedback.lower()
    matched: list[RoutingTarget] = []

    for cand in candidate_nodes:
        nid = cand["id"]
        prof = str(cand.get("profile", "")).lower()
        tokens = [
            t
            for t in (nid.lower().replace("-", "_").split("_") + prof.replace("-", "_").split("_"))
            if len(t) >= 3
        ]
        if nid.lower() in fb_low or any(tok in fb_low for tok in tokens):
            matched.append(RoutingTarget(node_id=SpecId(nid), instructions=user_feedback))

    if not matched:
        worker_cands = [c for c in candidate_nodes if c["type"] == "agent" and c["id"] != planner_node_id]
        chosen = worker_cands[-1] if worker_cands else candidate_nodes[-1]
        matched.append(RoutingTarget(node_id=SpecId(chosen["id"]), instructions=user_feedback))

    return PrincipalRoutingPlan(
        reasoning="Fallback routing matched target node(s) from pipeline structure.",
        targets=tuple(matched),
    )


async def route_feedback_to_nodes(
    *,
    spec: PipelineSpec,
    run_id: RunId,
    review_key: NodeKey,
    user_feedback: str,
    node_map: Mapping[str, NodeExecution],
    adapter_factory: AdapterFactory,
    storage: Storage,
    id_generator: IdGenerator,
    workspace_dir: Path | None = None,
    available_mcp_tools: Sequence[str] = (),
) -> PrincipalRoutingPlan:
    agent_map = {a.id: a for a in spec.agents}
    candidate_nodes: list[dict[str, Any]] = []

    for n in spec.nodes:
        if n.type not in ("agent", "validator"):
            continue
        last_exec = node_map.get(n.id)
        out_preview = ""
        if last_exec and last_exec.output is not None:
            out_preview = json.dumps(last_exec.output, ensure_ascii=False)[:400]

        if isinstance(n, AgentNode):
            ag = agent_map.get(n.agent_id)
            candidate_nodes.append({
                "id": n.id,
                "type": "agent",
                "profile": ag.profile if ag else n.agent_id,
                "role_instructions": (ag.role_instructions if ag else "")[:350],
                "task_instructions": n.config.task_instructions[:350],
                "last_status": last_exec.status.value if last_exec else "pending",
                "last_output_preview": out_preview,
            })
        else:
            candidate_nodes.append({
                "id": n.id,
                "type": "validator",
                "profile": "deterministic_validator",
                "role_instructions": "Deterministic file, syntax, AST import, and schema validator.",
                "task_instructions": "Validates created_files in workspace.",
                "last_status": last_exec.status.value if last_exec else "pending",
                "last_output_preview": out_preview,
            })

    if not candidate_nodes:
        raise ValueError("Pipeline has no agent or validator nodes to route feedback to.")

    if len(candidate_nodes) == 1:
        only_id = candidate_nodes[0]["id"]
        return PrincipalRoutingPlan(
            reasoning=f"Pipeline has a single worker node '{only_id}'; routing directly.",
            targets=(RoutingTarget(node_id=SpecId(only_id), instructions=user_feedback),),
        )

    planner_node, planner_agent = find_planner_agent_node(spec)
    profile_id = (
        spec.effective_llm_profile_id(planner_agent)
        if planner_agent is not None
        else (spec.default_llm_profile or next(iter(spec.llm_profiles), None))
    )
    llm_profile: LLMProfile | None = spec.llm_profiles.get(profile_id) if profile_id else None
    if llm_profile is None:
        return _fallback_route(user_feedback, candidate_nodes, planner_node.id if planner_node else None)

    event_node_id = planner_node.id if planner_node is not None else review_key.node_id
    ws_files = _list_workspace_files_preview(workspace_dir)
    reports_summary = load_recent_reports_summary(workspace_dir)
    proj_status = ""
    if workspace_dir and (workspace_dir / "PROJECT_STATUS.md").is_file():
        try:
            proj_status = (workspace_dir / "PROJECT_STATUS.md").read_text(encoding="utf-8", errors="replace")[:2500]
        except OSError:
            pass

    system_prompt = (
        "You are the Principal Orchestrator / Planner Agent.\n"
        "Review the user's feedback, PROJECT_STATUS.md, and the agents' execution reports (their thoughts, created files, and failures).\n"
        "Your job:\n"
        "1. Route edits/fixes DIRECTLY to ONLY the responsible node(s) in 'targets', WITHOUT re-running unrelated succeeded nodes.\n"
        "2. If an agent repeated a mistake, ignored conventions (like DB type or target folder), or a recurring pattern emerged, "
        "add a concise reusable rule in 'new_skills' (set profile='' for a shared project-wide rule).\n"
        "3. If a worker report shows it lacked an available MCP tool (e.g. 'web', 'http_api', 'telegram') from 'available_mcp_tools', "
        "grant it in 'grant_tools'.\n\n"
        "Respond strictly as raw JSON:\n"
        '{"reasoning": "...", "targets": [{"node_id": "...", "instructions": "..."}], '
        '"new_skills": [{"slug": "short_id", "title": "...", "content": "...", "profile": ""}], '
        '"grant_tools": [{"node_id": "...", "tools": ["web"]}]}'
    )

    user_prompt = json.dumps(
        {
            "user_feedback": user_feedback,
            "candidate_nodes": candidate_nodes,
            "available_mcp_tools": list(available_mcp_tools),
            "project_status": proj_status,
            "agent_reports": reports_summary,
            "workspace_files": ws_files,
        },
        ensure_ascii=False,
        indent=2,
    )

    estimator = HeuristicTokenEstimator(bytes_per_token=float(llm_profile.bytes_per_token))
    budget_cfg = ContextBudgetConfig(
        context_window=llm_profile.context_window,
        reserved_response_tokens=min(2048, llm_profile.reserved_response_tokens),
        safety_margin_ratio=llm_profile.safety_margin_ratio,
    )

    try:
        compiled = compile_context(
            budget_config=budget_cfg,
            estimator=estimator,
            system_prompt=system_prompt,
            task_prompt=user_prompt,
            role_name=event_node_id,
        )
        req = LLMRequest(
            model=llm_profile.model,
            messages=compiled.messages,
            tools=(),
            max_tokens=min(2048, llm_profile.reserved_response_tokens),
            temperature=0.0,
            metadata={
                "node_id": event_node_id,
                "iteration": review_key.iteration,
                "run_id": run_id,
                "role": "principal_router",
            },
        )

        adapter = adapter_factory(llm_profile)
        now_start = storage.clock.now()
        prompt_pid = id_generator.payload_id()

        def _write_started(tx) -> None:
            payloads.insert_payload(
                tx.conn,
                PayloadRecord(
                    payload_id=prompt_pid,
                    run_id=run_id,
                    kind=PayloadKind.llm_prompt,
                    content=redact_json_data({"messages": [m.model_dump(mode="json") for m in req.messages]}),
                    created_at=now_start,
                    expires_at=now_start + timedelta(days=30),
                ),
            )
            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.llm_started,
                    run_id=run_id,
                    node_id=event_node_id,
                    iteration=review_key.iteration,
                    attempt=1,
                    payload_id=prompt_pid,
                    data={"model": req.model, "step": 1, "phase": "principal_routing"},
                ),
                now_start,
            )

        await storage.write(_write_started)

        resp = await adapter.generate(req)
        cleaned = extract_json_payload(resp.content or "")
        parsed, _ = loads_strict(cleaned)

        valid_ids = {c["id"] for c in candidate_nodes}
        targets_raw = parsed.get("targets", []) if isinstance(parsed, Mapping) else []

        parsed_skills: list[SkillProposal] = []
        for sk_raw in (parsed.get("new_skills", []) if isinstance(parsed, Mapping) else []):
            if not isinstance(sk_raw, Mapping):
                continue
            raw_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", str(sk_raw.get("slug") or "shared_rule")).strip("_")[:60]
            if not raw_slug or not raw_slug[0].isalpha():
                raw_slug = f"rule_{raw_slug or 'item'}"
            title_s = str(sk_raw.get("title") or raw_slug).strip()[:160]
            content_s = str(sk_raw.get("content") or "").strip()[:1200]
            if content_s:
                parsed_skills.append(SkillProposal(
                    slug=SpecId(raw_slug),
                    title=title_s,
                    content=content_s,
                    profile=str(sk_raw.get("profile") or "").strip(),
                ))

        avail_tools_set = set(available_mcp_tools)
        parsed_grants: list[ToolGrant] = []
        for gr_raw in (parsed.get("grant_tools", []) if isinstance(parsed, Mapping) else []):
            if not isinstance(gr_raw, Mapping):
                continue
            gnid = str(gr_raw.get("node_id") or "").strip()
            gtools = [
                SpecId(str(t).strip())
                for t in (gr_raw.get("tools") or [])
                if str(t).strip() in avail_tools_set
            ]
            if gnid in valid_ids and gtools:
                parsed_grants.append(ToolGrant(node_id=SpecId(gnid), tools=tuple(dict.fromkeys(gtools))))

        valid_targets: list[RoutingTarget] = []
        seen_ids: set[str] = set()
        for item in targets_raw:
            if not isinstance(item, Mapping):
                continue
            tid = str(item.get("node_id", "")).strip()
            tinstr = str(item.get("instructions") or user_feedback).strip()
            if tid in valid_ids and tid not in seen_ids:
                seen_ids.add(tid)
                valid_targets.append(RoutingTarget(node_id=SpecId(tid), instructions=tinstr))

        reasoning = str(parsed.get("reasoning", "")).strip() if isinstance(parsed, Mapping) else ""
        if not valid_targets:
            fb_plan = _fallback_route(user_feedback, candidate_nodes, planner_node.id if planner_node else None)
            plan = PrincipalRoutingPlan(
                reasoning=fb_plan.reasoning,
                targets=fb_plan.targets,
                new_skills=tuple(parsed_skills),
                grant_tools=tuple(parsed_grants),
            )
        else:
            plan = PrincipalRoutingPlan(
                reasoning=reasoning,
                targets=tuple(valid_targets),
                new_skills=tuple(parsed_skills),
                grant_tools=tuple(parsed_grants),
            )

        thought_text = extract_thought(resp.content) or (
            f"Principal routed feedback directly to [{', '.join(t.node_id for t in plan.targets)}]: {plan.reasoning[:300]}"
        )
        now_done = storage.clock.now()
        resp_pid = id_generator.payload_id()

        def _write_done(tx) -> None:
            payloads.insert_payload(
                tx.conn,
                PayloadRecord(
                    payload_id=resp_pid,
                    run_id=run_id,
                    kind=PayloadKind.llm_response,
                    content=redact_json_data({"content": resp.content, "plan": plan.model_dump(mode="json")}),
                    created_at=now_done,
                    expires_at=now_done + timedelta(days=30),
                ),
            )
            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.llm_completed,
                    run_id=run_id,
                    node_id=event_node_id,
                    iteration=review_key.iteration,
                    attempt=1,
                    payload_id=resp_pid,
                    data={
                        "model": resp.model,
                        "usage": dict(resp.usage),
                        "step": 1,
                        "thought": str(redact_sensitive_text(thought_text))[:500],
                    },
                ),
                now_done,
            )

        await storage.write(_write_done)
        return plan
    except Exception as exc:
        logger.warning("Principal routing LLM call failed (%s); using deterministic fallback.", exc)
        return _fallback_route(user_feedback, candidate_nodes, planner_node.id if planner_node else None)


async def select_subagents_for_feedback(
    *,
    subagents: list[dict[str, Any]],
    operator_feedback: str,
    llm_adapter: LLMAdapter,
    model: str,
    context_window: int = 32_768,
    reserved_response_tokens: int = 2048,
    safety_margin_ratio: float = 0.1,
    workspace_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if len(subagents) <= 1 or not operator_feedback.strip():
        return subagents

    candidates_summary = [
        {
            "id": str(sa.get("id", "")),
            "profile": str(sa.get("profile", "")),
            "task_instructions": str(sa.get("task_instructions", ""))[:350],
        }
        for sa in subagents
    ]
    ws_files = _list_workspace_files_preview(workspace_dir)

    sys_prompt = (
        "You are the Principal Orchestrator. Select ONLY the sub-agent(s) needed to address the user's feedback.\n"
        "Do NOT select unrelated sub-agents whose files are already fine.\n"
        'Return raw JSON: {"reasoning": "...", "targets": [{"id": "...", "instructions": "..."}]}'
    )
    usr_prompt = json.dumps(
        {"user_feedback": operator_feedback, "subagents": candidates_summary, "workspace_files": ws_files},
        ensure_ascii=False,
        indent=2,
    )

    try:
        estimator = HeuristicTokenEstimator()
        compiled = compile_context(
            budget_config=ContextBudgetConfig(
                context_window=context_window,
                reserved_response_tokens=min(1500, reserved_response_tokens),
                safety_margin_ratio=safety_margin_ratio,
            ),
            estimator=estimator,
            system_prompt=sys_prompt,
            task_prompt=usr_prompt,
            role_name="principal_subagent_router",
        )
        resp = await llm_adapter.generate(
            LLMRequest(
                model=model,
                messages=compiled.messages,
                tools=(),
                max_tokens=min(1500, reserved_response_tokens),
                temperature=0.0,
            )
        )
        parsed, _ = loads_strict(extract_json_payload(resp.content or ""))
        targets = parsed.get("targets", []) if isinstance(parsed, Mapping) else []
        by_id = {str(sa.get("id", "")): dict(sa) for sa in subagents}
        selected: list[dict[str, Any]] = []
        for t in targets:
            if not isinstance(t, Mapping):
                continue
            sid = str(t.get("id", "")).strip()
            if sid in by_id:
                item = dict(by_id[sid])
                extra = str(t.get("instructions") or operator_feedback).strip()
                item["task_instructions"] = (
                    f"[TARGETED FIX REQUEST]: {extra}\n\n"
                    f"Original scope: {item.get('task_instructions', '')}"
                )
                selected.append(item)
        if selected:
            return selected
    except Exception as exc:
        logger.warning("Sub-agent feedback selection failed (%s); falling back to all provided subagents.", exc)

    return subagents