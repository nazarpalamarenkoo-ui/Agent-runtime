import asyncio
from collections.abc import Mapping
from datetime import timedelta
import json
import logging
from pathlib import Path
import re
from typing import Any
import uuid

from agent_runtime.common.ids import IdGenerator
from agent_runtime.common.redaction import redact_json_data, redact_sensitive_text
from agent_runtime.context.contracts import (
    ContextBudgetConfig,
    ContextOverflowError,
    ReactionKind,
    Turn,
    TurnReaction,
)
from agent_runtime.context.estimator import HeuristicTokenEstimator, TokenEstimator
from agent_runtime.context.manager import compile_context
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import EventDraft, EventType
from agent_runtime.contracts.nodes import ApprovalPolicyMode, SchemaRef
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.harness.builtins import (
    ASK_HUMAN_DESCRIPTOR,
    ASK_HUMAN_OPERATION,
    ASK_HUMAN_TOOL_SLUG,
    MEMORY_TOOL_SLUG,
    SAVE_SKILL_DESCRIPTOR,
    SAVE_SKILL_OPERATION,
    SPAWN_SUBAGENTS_DESCRIPTOR,
    SPAWN_SUBAGENTS_OPERATION,
    handle_save_skill,
    prepare_tool_catalog,
)
from agent_runtime.harness.checkpoints import (
    clear_step_checkpoint,
    load_approval_resume_state,
    load_step_checkpoint,
    persist_approval_checkpoint,
    save_step_checkpoint,
)
from agent_runtime.harness.contracts import HarnessConfig, ReasoningMode
from agent_runtime.harness.guards import HarnessGuards
from agent_runtime.harness.output_guard import (
    build_default_subagents_from_proposal,
    build_pseudo_json_spawn_args,
    check_files_written_to_disk,
    extract_expected_files_from_prompt,
    synthesize_fallback_completion,
)
from agent_runtime.harness.policy import DefaultPolicyV0, ToolPolicy
from agent_runtime.harness.react import (
    build_reflexion_message,
    compute_tool_call_signature,
    extract_json_payload,
    extract_thought,
    format_node_state_summary,
)
from agent_runtime.harness.subagents import audit_workspace_imports_and_docker, execute_spawn_subagents
from agent_runtime.harness.tool_runner import execute_tool_step
from agent_runtime.harness.tools import ToolDescriptor, ToolExecutor, parse_advertised_name
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.llm.contracts import (
    ChatMessage,
    LLMError,
    LLMRequest,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events, payloads
from agent_runtime.storage.writer import TransactionContext
from agent_runtime.validation.json_io import loads_strict
from agent_runtime.validation.schema_resolver import SchemaResolver

logger = logging.getLogger(__name__)


def strip_markdown_json_fences(text: str) -> str:
    return extract_json_payload(text)


class AgentHarness:
    def __init__(
        self,
        llm_adapter: LLMAdapter,
        storage: Storage,
        id_generator: IdGenerator,
        schema_resolver: SchemaResolver | None = None,
        policy: ToolPolicy | None = None,
        config: HarnessConfig | None = None,
        estimator: TokenEstimator | None = None,
        workspace_dir: Path | None = None,
        subagent_tools_loader: Any = None,
        subagent_adapter_resolver: Any = None,
    ) -> None:
        self.llm_adapter = llm_adapter
        self.storage = storage
        self.id_generator = id_generator
        self.schema_resolver = schema_resolver
        self.policy = policy or DefaultPolicyV0()
        self.config = config or HarnessConfig()
        self.estimator = estimator or HeuristicTokenEstimator()
        self.workspace_dir = workspace_dir
        self.subagent_tools_loader = subagent_tools_loader
        self.subagent_adapter_resolver = subagent_adapter_resolver

    def _requires_human_approval(self, desc: ToolDescriptor, policy_requires: bool) -> bool:
        if desc.tool == ASK_HUMAN_TOOL_SLUG and desc.operation == ASK_HUMAN_OPERATION:
            return True
        if desc.tool == ASK_HUMAN_TOOL_SLUG and desc.operation == SPAWN_SUBAGENTS_OPERATION:
            return self.config.approval_mode != ApprovalPolicyMode.autonomous
        if not self.config.enforce_approval:
            return False
        match self.config.approval_mode:
            case ApprovalPolicyMode.autonomous:
                return False
            case ApprovalPolicyMode.destructive_only:
                return desc.effect == ToolEffect.destructive
            case ApprovalPolicyMode.strict:
                return policy_requires

    async def run(
        self,
        key: NodeKey,
        attempt: int,
        model: str,
        system_prompt: str,
        user_prompt: str,
        allowed_tools: tuple[AllowedTool, ...],
        tool_descriptors: Mapping[str, ToolDescriptor],
        tool_executor: ToolExecutor | None,
        output_schema: SchemaRef | None,
        *,
        context_window: int = 32_768,
        reserved_response_tokens: int = 2048,
        safety_margin_ratio: float = 0.1,
        skills: tuple[str, ...] = (),
        node_input: Any = None,
        evidence: tuple[Any, ...] = (),
        agent_profile: str = "",
    ) -> Any:
        turns: list[Turn] = []
        effective_allowed_tools, effective_descriptors, tools_def, reverse_tool_lookup = prepare_tool_catalog(
            allowed_tools,
            tool_descriptors,
            allow_ask_human=self.config.allow_ask_human,
            allow_skill_learning=self.config.allow_skill_learning,
            allow_spawn_subagents=self.config.allow_spawn_subagents,
        )

        budget_cfg = ContextBudgetConfig(
            context_window=context_window,
            reserved_response_tokens=reserved_response_tokens,
            safety_margin_ratio=safety_margin_ratio,
        )

        is_fix_or_edit_mode = key.iteration > 1 or (
            isinstance(node_input, Mapping)
            and bool(
                node_input.get("principal_instructions")
                or node_input.get("user_feedback")
                or node_input.get("missing_upstream_requests")
                or node_input.get("feedback")
            )
        )

        policy_denial_count = 0
        total_tool_calls_count = 0
        total_tokens_consumed = 0
        length_recovery_count = 0
        schema_correction_attempted = False
        prose_retry_count = 0
        file_write_reminder_count = 0
        start_step = 1
        action_ledger: list[str] = []
        seen_call_signatures: dict[str, int] = {}
        used_call_ids: set[str] = set()
        mutation_recovery_mode = False
        guards = HarnessGuards(expected_paths=extract_expected_files_from_prompt(user_prompt))
        guards.seed_evidence(evidence)
        guards.seed_missing_expected_paths(self.workspace_dir)
        approved_resolutions: dict[str, dict[str, Any]] = {}
        resumed_checkpoint: dict[str, Any] | None = None

        if self.config.enforce_approval or self.config.allow_ask_human or self.config.allow_spawn_subagents:
            approved_resolutions, resumed_checkpoint = await load_approval_resume_state(self.storage, key, attempt)
            if resumed_checkpoint is not None:
                turns = [Turn.model_validate(t) for t in resumed_checkpoint.get("turns", [])]
                start_step = int(resumed_checkpoint.get("step", 1))
                counters = resumed_checkpoint.get("counters", {})
                policy_denial_count = int(counters.get("policy_denial_count", 0))
                total_tool_calls_count = int(counters.get("total_tool_calls_count", 0))
                total_tokens_consumed = int(counters.get("total_tokens_consumed", 0))
                schema_correction_attempted = bool(counters.get("schema_correction_attempted", False))
                action_ledger = list(resumed_checkpoint.get("action_ledger", []))
                seen_call_signatures = {
                    str(k): int(v) for k, v in resumed_checkpoint.get("seen_call_signatures", {}).items()
                }

        if resumed_checkpoint is None:
            step_cp = await load_step_checkpoint(self.storage, key)
            if step_cp is not None:
                cp_step_idx = int(step_cp.get("step_index", 0))
                if cp_step_idx >= max(1, self.config.max_steps - 2):
                    # Exhausted checkpoint from a prior failed run: clear it so Retry starts fresh at step 1
                    await clear_step_checkpoint(self.storage, key)
                    step_cp = None
            if step_cp is not None:
                turns = [Turn.model_validate(t) for t in step_cp.get("turns", [])]
                start_step = int(step_cp.get("step_index", 0)) + 1
                counters = step_cp.get("counters", {})
                policy_denial_count = int(counters.get("policy_denial_count", 0))
                total_tool_calls_count = int(counters.get("total_tool_calls_count", 0))
                total_tokens_consumed = int(counters.get("total_tokens_consumed", 0))
                schema_correction_attempted = bool(counters.get("schema_correction_attempted", False))
                action_ledger = list(step_cp.get("action_ledger", []))
                seen_call_signatures = {
                    str(k): int(v) for k, v in step_cp.get("seen_call_signatures", {}).items()
                }

        use_reflexion = self.config.reasoning_mode in (ReasoningMode.react, ReasoningMode.reflexion)

        for step in range(start_step, self.config.max_steps + 2):
            if step > self.config.max_steps and not schema_correction_attempted:
                break
            if resumed_checkpoint is not None and step == start_step:
                assistant_msg = ChatMessage.model_validate(resumed_checkpoint["assistant_message"])
                turn_reactions: list[TurnReaction] = [
                    TurnReaction.model_validate(r) for r in resumed_checkpoint.get("completed_reactions", [])
                ]
                already_done_ids = {r.call_id for r in turn_reactions if r.call_id is not None}
                pending_tcs = [tc for tc in assistant_msg.tool_calls if tc.id not in already_done_ids]
                resumed_checkpoint = None
            else:
                is_final_step = step >= self.config.max_steps
                can_call_tools = total_tool_calls_count < self.config.max_tool_calls and not is_final_step
                already_asked_human = any("runtime.ask_human" in entry for entry in action_ledger)
                already_spawned_team = any("runtime.spawn_subagents" in entry for entry in action_ledger)
                active_step_tools = (
                    tuple(
                        t for t in tools_def
                        if not (already_asked_human and t.name == ASK_HUMAN_DESCRIPTOR.advertised_name)
                        and not (already_spawned_team and t.name == SPAWN_SUBAGENTS_DESCRIPTOR.advertised_name)
                    )
                    if can_call_tools
                    else ()
                )
                if mutation_recovery_mode:
                    active_step_tools = tuple(
                        tool_def
                        for tool_def in active_step_tools
                        if (
                            (tool_desc := reverse_tool_lookup.get(tool_def.name)) is not None
                            and (
                                tool_desc.operation in ("write_file", "patch", "edit_lines")
                                or tool_desc.operation in ("run_check", "run_command")
                            )
                        )
                    )

                effective_user_prompt = user_prompt
                if mutation_recovery_mode:
                    effective_user_prompt += (
                        "\n\n[HARNESS RECOVERY — ONE MUTATION STEP]: A repeated read was blocked because this file has already been inspected. "
                        "Do not call read, read_range, read_outline, grep, or list_dir. Use the file content already present in the conversation. "
                        "Create or edit the assigned file now with the available write/patch tool, then run a relevant check if needed. "
                        "If the available context is insufficient, return valid JSON with a concise, specific blocker; do not claim the file is complete."
                    )
                if is_final_step:
                    effective_user_prompt += (
                        "\n\n[FINAL STEP: All tool operations are now complete. You must NOT call any tools. "
                        "Produce your final completion strictly as raw JSON matching the output schema now.]"
                    )

                state_summary = format_node_state_summary(action_ledger) if self.config.include_action_ledger else None
                nudge = guards.build_read_only_nudge()
                missing_nudge = guards.build_missing_file_nudge()
                nudges = [item for item in (nudge, missing_nudge) if item]
                if nudges:
                    nudge_text = " | ".join(nudges)
                    state_summary = f"{state_summary} | {nudge_text}" if state_summary else nudge_text
                try:
                    compiled = compile_context(
                        budget_config=budget_cfg,
                        estimator=self.estimator,
                        system_prompt=system_prompt,
                        task_prompt=effective_user_prompt,
                        role_name=key.node_id,
                        skills=skills,
                        node_input=node_input,
                        node_state_summary=state_summary,
                        evidence=evidence,
                        turns=tuple(turns),
                        tools_def=active_step_tools,
                        append_state_as_trailing_message=True,
                    )
                except ContextOverflowError as cerr:
                    raise NodeExecutionError(cerr.error) from cerr

                estimated_prompt_tokens = compiled.report.total_estimated_tokens
                projected_tokens = total_tokens_consumed + estimated_prompt_tokens
                if projected_tokens > self.config.max_total_tokens:
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.token_budget_exceeded,
                            message=(
                                f"Projected total tokens ({projected_tokens}) exceed node budget ({self.config.max_total_tokens}). "
                                "Execution stopped before LLM call to save costs."
                            ),
                        )
                    )

                req = LLMRequest(
                    model=model,
                    messages=compiled.messages,
                    tools=active_step_tools,
                    max_tokens=reserved_response_tokens,
                    temperature=0.0,
                    metadata={
                        "node_id": key.node_id,
                        "iteration": key.iteration,
                        "attempt": attempt,
                        "step": step,
                        "run_id": key.run_id,
                    },
                )

                prompt_payload_id = self.id_generator.payload_id()
                now_start = self.storage.clock.now()

                def _write_started(tx: TransactionContext) -> None:
                    payloads.insert_payload(
                        tx.conn,
                        PayloadRecord(
                            payload_id=prompt_payload_id,
                            run_id=key.run_id,
                            kind=PayloadKind.llm_prompt,
                            content=redact_json_data({
                                "messages": [m.model_dump(mode="json") for m in req.messages],
                                "tools": [t.model_dump(mode="json") for t in req.tools],
                            }),
                            created_at=now_start,
                            expires_at=now_start + timedelta(days=30),
                        ),
                    )
                    events.insert_event(
                        tx.conn,
                        EventDraft(
                            type=EventType.llm_started,
                            run_id=key.run_id,
                            node_id=key.node_id,
                            iteration=key.iteration,
                            attempt=attempt,
                            payload_id=prompt_payload_id,
                            data={
                                "model": req.model,
                                "step": step,
                                "context_report": compiled.report.model_dump(mode="json"),
                            },
                        ),
                        now_start,
                    )

                await self.storage.write(_write_started)

                try:
                    response = await self.llm_adapter.generate(req)
                except asyncio.CancelledError:
                    await asyncio.shield(
                        self._record_llm_failed(key, attempt, ErrorCode.node_timeout, "LLM call cancelled/timed out", step)
                    )
                    raise
                except LLMError as err:
                    await self._record_llm_failed(key, attempt, err.code, err.message, step, err.details)
                    details = {"retry_after": err.retry_after} if err.retry_after is not None else None
                    merged_details = {**(err.details or {}), **(details or {})} or None
                    raise NodeExecutionError(StructuredError.create(code=err.code, message=err.message, details=merged_details)) from err
                except TimeoutError as err:
                    await self._record_llm_failed(key, attempt, ErrorCode.llm_timeout, str(err), step)
                    raise NodeExecutionError(StructuredError.create(code=ErrorCode.llm_timeout, message=f"LLM timeout: {err}")) from err
                except Exception as err:
                    await self._record_llm_failed(key, attempt, ErrorCode.internal_error, str(err), step)
                    raise NodeExecutionError(StructuredError.create(code=ErrorCode.internal_error, message=str(err))) from err

                usage = response.usage or {}
                reported_tokens = int(usage.get("total_tokens", 0))
                step_tokens = (
                    reported_tokens
                    if reported_tokens > 0
                    else (estimated_prompt_tokens + self.estimator.estimate_text(response.content))
                )
                total_tokens_consumed += step_tokens
                if total_tokens_consumed > self.config.max_total_tokens:
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.token_budget_exceeded,
                            message=f"Total tokens consumed ({total_tokens_consumed}) exceeded budget limit ({self.config.max_total_tokens})",
                        )
                    )

                unique_tool_calls: list[ToolCallMessage] = []
                for tc_idx, tc in enumerate(response.tool_calls):
                    base_cid = (tc.id or "").strip()
                    if base_cid and base_cid not in used_call_ids:
                        safe_cid = base_cid
                    else:
                        prefix = f"call_{str(key.run_id)[:8]}_{key.node_id[:8]}_{step}_{tc_idx}"
                        safe_cid = f"{prefix}_{uuid.uuid4().hex[:6]}"
                    used_call_ids.add(safe_cid)
                    unique_tool_calls.append(tc.model_copy(update={"id": safe_cid}))

                extracted_thought = extract_thought(response.content)
                if not extracted_thought and unique_tool_calls:
                    t_names = [t.function.name for t in unique_tool_calls]
                    targets = [
                        f" (path='{t.function.arguments['path']}')"
                        for t in unique_tool_calls
                        if isinstance(t.function.arguments, Mapping) and "path" in t.function.arguments
                    ]
                    extracted_thought = f"Executing tool action: {', '.join(t_names)}{targets[0] if targets else ''}"
                elif not extracted_thought and response.content:
                    single_line = " ".join(response.content.strip().split())
                    if single_line:
                        extracted_thought = f"Response (step {step}): {single_line[:300]}"

                clean_history_content = (
                    re.sub(r"<think>.*?</think>", "", response.content, flags=re.DOTALL | re.IGNORECASE).strip()
                    if response.content
                    else None
                )
                assistant_msg = ChatMessage(
                    role="assistant",
                    content=clean_history_content,
                    tool_calls=tuple(unique_tool_calls),
                )
                turn_reactions = []
                pending_tcs = list(unique_tool_calls)

                resp_payload_id = self.id_generator.payload_id()
                now_resp = self.storage.clock.now()

                def _write_completed(tx: TransactionContext) -> None:
                    payloads.insert_payload(
                        tx.conn,
                        PayloadRecord(
                            payload_id=resp_payload_id,
                            run_id=key.run_id,
                            kind=PayloadKind.llm_response,
                            content=redact_json_data({
                                "content": assistant_msg.content,
                                "tool_calls": [tc.model_dump(mode="json") for tc in assistant_msg.tool_calls],
                                "usage": response.usage,
                            }),
                            created_at=now_resp,
                            expires_at=now_resp + timedelta(days=30),
                        ),
                    )
                    completed_meta: dict[str, Any] = {"model": response.model, "usage": dict(response.usage), "step": step}
                    if extracted_thought:
                        completed_meta["thought"] = str(redact_sensitive_text(extracted_thought))
                    events.insert_event(
                        tx.conn,
                        EventDraft(
                            type=EventType.llm_completed,
                            run_id=key.run_id,
                            node_id=key.node_id,
                            iteration=key.iteration,
                            attempt=attempt,
                            payload_id=resp_payload_id,
                            data=completed_meta,
                        ),
                        now_resp,
                    )

                await self.storage.write(_write_completed)

                if response.finish_reason == "length" and not assistant_msg.tool_calls:
                    if length_recovery_count < 2 and step < self.config.max_steps:
                        length_recovery_count += 1
                        msg = (
                            "Your generation was truncated at the output token limit (finish_reason='length'). "
                            "Write shorter, modular chunks (< 120 lines per 'fs__write_file' call) or split code across files."
                        )
                        rx = TurnReaction(
                            kind=ReactionKind.schema_violation,
                            content=build_reflexion_message("OutputTruncated", msg) if use_reflexion else msg,
                            is_error=True,
                        )
                        turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=(rx,)))
                        continue
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.llm_invalid_output,
                            message=(
                                "LLM generation was truncated by provider (finish_reason='length'). "
                                "Increase reserved_response_tokens in LLMProfile or reduce output size."
                            ),
                            retryable=False,
                        )
                    )

            if assistant_msg.tool_calls:
                if step >= self.config.max_steps:
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.max_iterations_exceeded,
                            message=f"Agent reached max steps ({self.config.max_steps}) with pending tool calls.",
                        )
                    )

                # Fast path: execute parallel pure read-only tool batches concurrently via asyncio.gather
                can_parallel_read = (
                    len(pending_tcs) > 1
                    and total_tool_calls_count + len(pending_tcs) <= self.config.max_tool_calls
                    and all(not tc.function.parse_error for tc in pending_tcs)
                )
                parallel_batch: list[tuple[ToolCallMessage, ToolDescriptor, str]] = []
                if can_parallel_read:
                    for tc in pending_tcs:
                        d = reverse_tool_lookup.get(tc.function.name)
                        if (
                            d is None
                            or d.effect != ToolEffect.read
                            or d.tool in (ASK_HUMAN_TOOL_SLUG, MEMORY_TOOL_SLUG)
                            or d.operation in ("run_check", "run_command")
                            or tc.id in approved_resolutions
                        ):
                            can_parallel_read = False
                            break
                        dec = self.policy.authorize(
                            tool=d.tool,
                            operation=d.operation,
                            arguments=tc.function.arguments,
                            allowed_tools=tuple(effective_allowed_tools),
                            descriptor=d,
                            descriptors=effective_descriptors,
                        )
                        if not dec.allowed or self._requires_human_approval(d, dec.requires_approval):
                            can_parallel_read = False
                            break
                        sig = compute_tool_call_signature(d.tool, d.operation, tc.function.arguments)
                        if self.config.detect_repetitions and sig in seen_call_signatures:
                            can_parallel_read = False
                            break
                        if guards.is_blocked_read(d.tool, d.operation, tc.function.arguments):
                            can_parallel_read = False
                            break
                        parallel_batch.append((tc, d, sig))

                if can_parallel_read and len(parallel_batch) == len(pending_tcs):
                    total_tool_calls_count += len(parallel_batch)
                    guards.end_step(step_had_progress=False)
                    observations = await asyncio.gather(
                        *(
                            execute_tool_step(
                                storage=self.storage,
                                id_generator=self.id_generator,
                                config=self.config,
                                workspace_dir=self.workspace_dir,
                                key=key,
                                attempt=attempt,
                                call_id=tc.id,
                                tool=d.tool,
                                operation=d.operation,
                                effect=d.effect,
                                args=tc.function.arguments,
                                executor=tool_executor,
                            )
                            for tc, d, _ in parallel_batch
                        )
                    )
                    for (tc, d, sig), obs in zip(parallel_batch, observations, strict=True):
                        target_hint = f"(path='{tc.function.arguments['path']}')" if isinstance(tc.function.arguments.get("path"), str) else ""
                        if obs.success:
                            seen_call_signatures[sig] = step
                            guards.record_success(d.tool, d.operation, tc.function.arguments)
                            raw_str = obs.data if isinstance(obs.data, str) else json.dumps(obs.data, ensure_ascii=False)
                            action_ledger.append(f"Step {step}: {d.tool}.{d.operation}{target_hint} -> succeeded")
                        else:
                            err_msg = obs.error.message if obs.error else "Tool execution failed"
                            err_msg, cache_sig = guards.record_error(d.tool, d.operation, tc.function.arguments, err_msg)
                            if cache_sig:
                                seen_call_signatures[sig] = step
                            action_ledger.append(f"Step {step}: {d.tool}.{d.operation}{target_hint} -> failed")
                            raw_str = build_reflexion_message("ToolFailed", err_msg, tool_name=f"{d.tool}.{d.operation}") if use_reflexion else f"ERROR: {err_msg}"
                        turn_reactions.append(
                            TurnReaction(
                                call_id=tc.id,
                                kind=ReactionKind.tool_result,
                                tool_name=d.tool,
                                content=str(redact_sensitive_text(raw_str)),
                                is_error=not obs.success,
                                is_truncated=obs.is_truncated,
                                payload_id=obs.payload_id,
                            )
                        )
                    turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=tuple(turn_reactions)))
                    if guards.consecutive_read_only_steps >= guards.read_only_stop_threshold:
                        raise NodeExecutionError(StructuredError.create(
                            code=ErrorCode.tool_failed,
                            message=(
                                f"Agent stopped after {guards.consecutive_read_only_steps} consecutive steps without a file change or verification. "
                                "The task is making no progress. Create or edit the remaining deliverables, run a relevant check, "
                                "or report the specific blocker."
                            ),
                        ))
                    continue

                step_had_progress = False
                for tc in pending_tcs:
                    total_tool_calls_count += 1
                    if total_tool_calls_count > self.config.max_tool_calls:
                        raise NodeExecutionError(
                            StructuredError.create(
                                code=ErrorCode.max_iterations_exceeded,
                                message=f"Max tool calls limit ({self.config.max_tool_calls}) exceeded",
                            )
                        )

                    if tc.function.parse_error:
                        policy_denial_count += 1
                        err_msg = f"Failed to parse JSON arguments: {tc.function.parse_error}"
                        rx_text = (
                            build_reflexion_message("InvalidArguments", err_msg, tool_name=tc.function.name)
                            if use_reflexion else f"ERROR [InvalidArguments]: {err_msg}"
                        )
                        turn_reactions.append(
                            TurnReaction(call_id=tc.id, kind=ReactionKind.schema_violation, tool_name=tc.function.name, content=rx_text, is_error=True)
                        )
                        if policy_denial_count >= self.config.max_policy_denials:
                            raise NodeExecutionError(StructuredError.create(code=ErrorCode.policy_denied, message=f"Node stopped: exceeded maximum allowed policy denials ({self.config.max_policy_denials})"))
                        continue

                    desc = reverse_tool_lookup.get(tc.function.name)
                    if desc is None:
                        parsed_name = parse_advertised_name(tc.function.name)
                        tool_name = parsed_name[0] if parsed_name else tc.function.name
                        op_name = parsed_name[1] if parsed_name else "default"
                        policy_denial_count += 1
                        denial_err = StructuredError.create(code=ErrorCode.policy_denied, message=f"Action denied: no descriptor found for advertised tool '{tc.function.name}'")
                        await self._record_policy_denied(key, attempt, tool_name, op_name, denial_err)
                        rx_text = (
                            build_reflexion_message("PolicyDenied", denial_err.message, tool_name=tool_name)
                            if use_reflexion else f"ERROR [PolicyDenied]: {denial_err.message}"
                        )
                        turn_reactions.append(TurnReaction(call_id=tc.id, kind=ReactionKind.policy_denied, tool_name=tool_name, content=rx_text, is_error=True))
                        if policy_denial_count >= self.config.max_policy_denials:
                            raise NodeExecutionError(StructuredError.create(code=ErrorCode.policy_denied, message=f"Node stopped: exceeded maximum allowed policy denials ({self.config.max_policy_denials})"))
                        continue

                    resolution_info = approved_resolutions.get(tc.id)
                    effective_args: Mapping[str, Any] = tc.function.arguments
                    if resolution_info is not None and isinstance(resolution_info.get("modified_args"), Mapping):
                        effective_args = dict(resolution_info["modified_args"])

                    decision = self.policy.authorize(
                        tool=desc.tool,
                        operation=desc.operation,
                        arguments=effective_args,
                        allowed_tools=tuple(effective_allowed_tools),
                        descriptor=desc,
                        descriptors=effective_descriptors,
                    )
                    if not decision.allowed:
                        policy_denial_count += 1
                        denial_err = decision.denial_error or StructuredError.create(code=ErrorCode.policy_denied, message="Action denied by policy")
                        await self._record_policy_denied(key, attempt, desc.tool, desc.operation, denial_err)
                        rx_text = (
                            build_reflexion_message("PolicyDenied", denial_err.message, tool_name=desc.tool)
                            if use_reflexion else f"ERROR [PolicyDenied]: {denial_err.message}"
                        )
                        turn_reactions.append(TurnReaction(call_id=tc.id, kind=ReactionKind.policy_denied, tool_name=desc.tool, content=rx_text, is_error=True))
                        if policy_denial_count >= self.config.max_policy_denials:
                            raise NodeExecutionError(StructuredError.create(code=ErrorCode.policy_denied, message=f"Node stopped: exceeded maximum allowed policy denials ({self.config.max_policy_denials})"))
                        continue

                    recovery_msg = guards.check_missing_file_recovery(
                        desc.tool,
                        desc.operation,
                        effective_args,
                    )
                    if recovery_msg is not None:
                        blocked_sig = compute_tool_call_signature(desc.tool, desc.operation, effective_args)
                        if guards.register_blocked_call(blocked_sig):
                            target = str(effective_args.get("path") or "")
                            raise NodeExecutionError(StructuredError.create(
                                code=ErrorCode.tool_failed,
                                message=(
                                    f"Agent stopped after repeating a harness-blocked action for '{target}'. "
                                    "The missing deliverable recovery did not make progress; create the required file with fs__write_file."
                                ),
                            ))
                        turn_reactions.append(
                            TurnReaction(
                                call_id=tc.id,
                                kind=ReactionKind.tool_result,
                                tool_name=desc.tool,
                                content=recovery_msg,
                                is_error=True,
                            )
                        )
                        continue

                    call_sig = compute_tool_call_signature(desc.tool, desc.operation, effective_args)
                    if self.config.detect_repetitions and call_sig in seen_call_signatures:
                        is_repeated_read = desc.tool == "fs" and desc.operation in ("read", "read_range", "read_outline")
                        if is_repeated_read:
                            target = str(effective_args.get("path") or "")
                            mutation_recovery_mode = True
                            turn_reactions.append(TurnReaction(
                                call_id=tc.id,
                                kind=ReactionKind.tool_result,
                                tool_name=desc.tool,
                                content=(
                                    f"[Read Loop Recovery]: Repeated read of '{target}' was skipped because its content is already available. "
                                    "The next step is restricted to file creation/edits and checks. Use the content already returned."
                                ),
                                is_error=True,
                            ))
                            continue
                        if call_sig in guards.blocked_call_signatures:
                            target = str(effective_args.get("path") or "")
                            raise NodeExecutionError(StructuredError.create(
                                code=ErrorCode.tool_failed,
                                message=(
                                    f"Agent stopped after repeating the same read or harness-blocked action for '{target}'. "
                                    "Use the information already returned to make a targeted edit, choose a different action, "
                                    "or report the concrete blocker."
                                ),
                            ))
                        prev_step = seen_call_signatures[call_sig]
                        dup_msg = (
                            f"[System Repetition Guard]: You already called '{desc.tool}.{desc.operation}' "
                            f"with identical arguments at step {prev_step}. Duplicate execution was skipped. "
                            "Proceed to the next action or output your final JSON response matching the schema."
                        )
                        turn_reactions.append(TurnReaction(call_id=tc.id, kind=ReactionKind.tool_result, tool_name=desc.tool, content=dup_msg, is_error=True))
                        continue

                    read_guard_msg = guards.check_read_guard(desc.tool, desc.operation, effective_args)
                    if read_guard_msg is not None:
                        if guards.register_blocked_call(call_sig):
                            target = str(effective_args.get("path") or "")
                            mutation_recovery_mode = True
                            read_guard_msg = (
                                f"[Read Loop Recovery]: Repeated read of '{target}' was blocked. "
                                "The next step is restricted to file creation/edits and checks. Use the content already returned; "
                                "create the assigned file or make a targeted edit now."
                            )
                        turn_reactions.append(TurnReaction(call_id=tc.id, kind=ReactionKind.tool_result, tool_name=desc.tool, content=read_guard_msg, is_error=True))
                        continue

                    if self._requires_human_approval(desc, decision.requires_approval) and resolution_info is None:
                        await persist_approval_checkpoint(
                            storage=self.storage,
                            id_generator=self.id_generator,
                            key=key,
                            attempt=attempt,
                            step=step,
                            call_id=tc.id,
                            tool=desc.tool,
                            operation=desc.operation,
                            effect=desc.effect,
                            arguments=effective_args,
                            turns=turns,
                            assistant_message=assistant_msg,
                            completed_reactions=turn_reactions,
                            action_ledger=action_ledger,
                            seen_call_signatures=seen_call_signatures,
                            counters={
                                "policy_denial_count": policy_denial_count,
                                "total_tool_calls_count": total_tool_calls_count - 1,
                                "total_tokens_consumed": total_tokens_consumed,
                                "schema_correction_attempted": schema_correction_attempted,
                            },
                        )

                    if desc.tool == MEMORY_TOOL_SLUG and desc.operation == SAVE_SKILL_OPERATION:
                        res_json = await handle_save_skill(
                            storage=self.storage,
                            id_generator=self.id_generator,
                            key=key,
                            agent_profile=agent_profile,
                            workspace_dir=self.workspace_dir,
                            args=effective_args,
                        )
                        seen_call_signatures[call_sig] = step
                        action_ledger.append(f"Step {step}: memory.save_skill(slug='{effective_args.get('slug', '')}') -> saved")
                        turn_reactions.append(TurnReaction(call_id=tc.id, kind=ReactionKind.tool_result, tool_name=desc.tool, content=res_json, is_error=False))
                        continue

                    if desc.tool == ASK_HUMAN_TOOL_SLUG and desc.operation == ASK_HUMAN_OPERATION:
                        user_reply = (
                            str(resolution_info["feedback"]).strip()
                            if (resolution_info is not None and resolution_info.get("feedback"))
                            else "Approved. Proceed with the proposed architecture and stack."
                        )
                        seen_call_signatures[call_sig] = step
                        action_ledger.append(f"Step {step}: runtime.ask_human -> answered")
                        next_hint = (
                            "[MANDATORY NEXT STEP]: Now that the architecture/stack is confirmed, "
                            "you MUST call 'runtime__spawn_subagents' with the 'subagents' list so the human operator "
                            "can review the specialists, assign their LLM models, and approve spawning them in the HITL Gate!"
                            if self.config.allow_spawn_subagents
                            else "[NEXT STEP]: Incorporate the human operator's answers above, write your output document using 'fs__write_file', and then return your final JSON."
                        )
                        turn_reactions.append(TurnReaction(call_id=tc.id, kind=ReactionKind.tool_result, tool_name=desc.tool, content=f"[Human Operator Response]: {user_reply}\n{next_hint}", is_error=False))
                        continue

                    if desc.tool == ASK_HUMAN_TOOL_SLUG and desc.operation == SPAWN_SUBAGENTS_OPERATION:
                        op_fb = (
                            str(resolution_info["feedback"]).strip()
                            if (resolution_info is not None and resolution_info.get("feedback"))
                            else None
                        )
                        if bool(effective_args.get("review_stage")) and (
                            not op_fb or op_fb.lower() in ("ok", "approve", "approved", "done", "lgtm", "все ок", "ок")
                        ):
                            prev_files = effective_args.get("created_files", [])
                            return {
                                "status": "completed",
                                "summary": "All sub-agent waves completed and verified by human operator.",
                                "created_files": prev_files if isinstance(prev_files, list) else [],
                                "items": prev_files if isinstance(prev_files, list) else [],
                            }

                        spawn_args = dict(effective_args)
                        if not isinstance(spawn_args.get("subagents"), list) or not spawn_args.get("subagents"):
                            q_text = str(spawn_args.get("question") or spawn_args.get("reason") or user_prompt)
                            spawn_args["reason"] = q_text
                            spawn_args["shared_contract"] = q_text
                            spawn_args["subagents"] = build_default_subagents_from_proposal(q_text)

                        if bool(effective_args.get("review_stage")) and op_fb:
                            op_fb = (
                                f"ITERATIVE FIX REQUEST FROM HUMAN OPERATOR:\n{op_fb}\n"
                                "Use 'fs__list_dir' and 'fs__read' to inspect the existing files in workspace, "
                                "and use 'fs__write_file' or 'fs__patch' to complete/fix the code completely!"
                            )

                        spawn_res = await execute_spawn_subagents(
                            llm_adapter=self.llm_adapter,
                            storage=self.storage,
                            id_generator=self.id_generator,
                            schema_resolver=self.schema_resolver,
                            policy=self.policy,
                            config=self.config,
                            estimator=self.estimator,
                            workspace_dir=self.workspace_dir,
                            subagent_tools_loader=self.subagent_tools_loader,
                            subagent_adapter_resolver=self.subagent_adapter_resolver,
                            parent_key=key,
                            model=model,
                            args=spawn_args,
                            output_schema=output_schema,
                            context_window=context_window,
                            reserved_response_tokens=reserved_response_tokens,
                            safety_margin_ratio=safety_margin_ratio,
                            skills=skills,
                            evidence=evidence,
                            default_allowed_tools=tuple(allowed_tools),
                            default_descriptors=effective_descriptors,
                            default_executor=tool_executor,
                            operator_feedback=op_fb,
                        )
                        audit_warnings = audit_workspace_imports_and_docker(self.workspace_dir)
                        created_list = spawn_res.get("created_files", [])
                        cycle_num = int(spawn_args.get("cycle_number", 1))
                        review_call_id = f"call_review_{str(key.run_id)[:8]}_{key.node_id[:8]}_{step}_c{cycle_num}"
                        audit_summary = (
                            "\n[AST/Docker Audit Warnings]:\n- " + "\n- ".join(audit_warnings)
                            if audit_warnings else "\n[AST Import & Dockerfile checks passed]"
                        )
                        review_args: dict[str, Any] = {
                            "review_stage": True,
                            "cycle_number": cycle_num + 1,
                            "reason": (
                                f"Cycle #{cycle_num} finished. Created/updated files: {', '.join(created_list) or 'check workspace'}.{audit_summary}\n\n"
                                "Inspect the files in your workspace:\n"
                                "- If everything is complete and working, click Finish.\n"
                                "- If any file needs fixes, write what to fix in Feedback and run next cycle."
                            ),
                            "execution_mode": spawn_args.get("execution_mode", "parallel"),
                            "shared_contract": spawn_args.get("shared_contract", ""),
                            "default_provider": spawn_args.get("default_provider", ""),
                            "default_model": spawn_args.get("default_model", ""),
                            "default_credentials_ref": spawn_args.get("default_credentials_ref", ""),
                            "created_files": created_list,
                            "subagents": spawn_args.get("subagents", []),
                        }
                        review_tc = ToolCallMessage(
                            id=review_call_id,
                            type="function",
                            function=ToolCallFunction(name=SPAWN_SUBAGENTS_DESCRIPTOR.advertised_name, arguments=review_args),
                        )
                        review_msg = ChatMessage(role="assistant", content=f"Completed cycle #{cycle_num}. Awaiting human workspace review.", tool_calls=(review_tc,))
                        await persist_approval_checkpoint(
                            storage=self.storage,
                            id_generator=self.id_generator,
                            key=key,
                            attempt=attempt,
                            step=step,
                            call_id=review_call_id,
                            tool=ASK_HUMAN_TOOL_SLUG,
                            operation=SPAWN_SUBAGENTS_OPERATION,
                            effect=ToolEffect.destructive,
                            arguments=review_args,
                            turns=turns,
                            assistant_message=review_msg,
                            completed_reactions=[],
                            action_ledger=action_ledger,
                            seen_call_signatures=seen_call_signatures,
                            counters={
                                "policy_denial_count": 0,
                                "total_tool_calls_count": max(0, total_tool_calls_count - 1),
                                "total_tokens_consumed": total_tokens_consumed,
                                "schema_correction_attempted": False,
                            },
                        )

                    if (
                        resolution_info is not None
                        and isinstance(resolution_info.get("feedback"), str)
                        and resolution_info["feedback"].strip()
                        and not isinstance(resolution_info.get("modified_args"), Mapping)
                    ):
                        steer_fb = resolution_info["feedback"].strip()
                        action_ledger.append(f"Step {step}: {desc.tool}.{desc.operation} -> steered_by_human")
                        turn_reactions.append(
                            TurnReaction(
                                call_id=tc.id,
                                kind=ReactionKind.tool_result,
                                tool_name=desc.tool,
                                content=f"[Human Operator Steering Feedback — Action skipped]: {steer_fb}",
                                is_error=False,
                            )
                        )
                        continue

                    rbw_msg = guards.check_read_before_write_guard(desc.tool, desc.operation, effective_args, self.workspace_dir)
                    if rbw_msg is not None:
                        if guards.register_blocked_call(call_sig):
                            target = str(effective_args.get("path") or "")
                            raise NodeExecutionError(StructuredError.create(
                                code=ErrorCode.tool_failed,
                                message=(
                                    f"Agent stopped after repeating a write blocked by the read-before-write guard for '{target}'. "
                                    "Read the target once, then use a targeted patch, or report why it cannot be edited."
                                ),
                            ))
                        turn_reactions.append(
                            TurnReaction(
                                call_id=tc.id,
                                kind=ReactionKind.tool_result,
                                tool_name=desc.tool,
                                content=rbw_msg,
                                is_error=True,
                            )
                        )
                        continue

                    obs = await execute_tool_step(
                        storage=self.storage,
                        id_generator=self.id_generator,
                        config=self.config,
                        workspace_dir=self.workspace_dir,
                        key=key,
                        attempt=attempt,
                        call_id=tc.id,
                        tool=desc.tool,
                        operation=desc.operation,
                        effect=desc.effect,
                        args=effective_args,
                        executor=tool_executor,
                    )

                    target_hint = f"(path='{effective_args['path']}')" if isinstance(effective_args.get("path"), str) else ""
                    if obs.success:
                        is_mutation_op = (
                            desc.effect in (ToolEffect.write, ToolEffect.destructive)
                            or desc.operation in ("write_file", "patch", "edit_lines", "delete_file", "move_file")
                        )
                        is_check_cmd = desc.operation in ("run_check", "run_command")
                        if is_mutation_op:
                            seen_call_signatures.clear()
                        elif not is_check_cmd:
                            seen_call_signatures[call_sig] = step

                        if guards.record_success(
                            desc.tool,
                            desc.operation,
                            effective_args,
                            is_mutation=is_mutation_op,
                            is_check=is_check_cmd,
                        ):
                            step_had_progress = True
                        if is_mutation_op:
                            mutation_recovery_mode = False
                        raw_data_str = obs.data if isinstance(obs.data, str) else json.dumps(obs.data, ensure_ascii=False)
                        if "Generation hit token limit" in raw_data_str:
                            action_ledger.append(f"Step {step}: {desc.tool}.{desc.operation}{target_hint} -> incomplete_truncated")
                            raw_str = f"{raw_data_str}\n[Notice: File generation was truncated at token limit. Use 'fs__patch' with old_text='__APPEND__' to complete the remaining lines.]"
                        elif desc.operation in ("write_file", "patch", "edit_lines", "delete_file", "move_file"):
                            action_ledger.append(f"Step {step}: {desc.tool}.{desc.operation}{target_hint} -> succeeded")
                            raw_str = raw_data_str
                        else:
                            action_ledger.append(f"Step {step}: {desc.tool}.{desc.operation}{target_hint} -> succeeded")
                            raw_str = raw_data_str
                    else:
                        err_msg = obs.error.message if obs.error else "Tool execution failed"
                        err_msg, cache_sig = guards.record_error(desc.tool, desc.operation, effective_args, err_msg)
                        if cache_sig:
                            seen_call_signatures[call_sig] = step
                        action_ledger.append(f"Step {step}: {desc.tool}.{desc.operation}{target_hint} -> failed")
                        raw_str = build_reflexion_message("ToolFailed", err_msg, tool_name=f"{desc.tool}.{desc.operation}") if use_reflexion else f"ERROR: {err_msg}"

                    turn_reactions.append(
                        TurnReaction(
                            call_id=tc.id,
                            kind=ReactionKind.tool_result,
                            tool_name=desc.tool,
                            content=str(redact_sensitive_text(raw_str)),
                            is_error=not obs.success,
                            is_truncated=obs.is_truncated,
                            payload_id=obs.payload_id,
                        )
                    )

                guards.end_step(step_had_progress=step_had_progress)
                turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=tuple(turn_reactions)))
                if guards.consecutive_read_only_steps >= guards.read_only_stop_threshold:
                    raise NodeExecutionError(StructuredError.create(
                        code=ErrorCode.tool_failed,
                        message=(
                            f"Agent stopped after {guards.consecutive_read_only_steps} consecutive steps without a file change or verification. "
                            "The task is making no progress. Create or edit the remaining deliverables, run a relevant check, "
                            "or report the specific blocker."
                        ),
                    ))
                await save_step_checkpoint(
                    storage=self.storage,
                    key=key,
                    step_index=step,
                    turns=turns,
                    action_ledger=action_ledger,
                    seen_call_signatures=seen_call_signatures,
                    counters={
                        "policy_denial_count": policy_denial_count,
                        "total_tool_calls_count": total_tool_calls_count,
                        "total_tokens_consumed": total_tokens_consumed,
                        "schema_correction_attempted": schema_correction_attempted,
                    },
                )
                continue

            cleaned_content = extract_json_payload(response.content or "")
            try:
                parsed, _ = loads_strict(cleaned_content)
            except json.JSONDecodeError as parse_err:
                if output_schema is None:
                    # Free-form agent node without strict output_schema: accept natural text/markdown summary
                    fallback_meta = synthesize_fallback_completion(action_ledger, self.workspace_dir)
                    parsed = {
                        "status": "completed",
                        "text": (response.content or "").strip(),
                        "summary": (response.content or "").strip()[:500] or fallback_meta["summary"],
                        "created_files": fallback_meta["created_files"],
                    }
                else:
                    can_nudge_prose = (step < self.config.max_steps and prose_retry_count < 3) or (
                        step == self.config.max_steps and not schema_correction_attempted
                    )
                    if can_nudge_prose:
                        prose_retry_count += 1
                        if step >= self.config.max_steps:
                            schema_correction_attempted = True
                        if active_step_tools and step < self.config.max_steps:
                            msg = (
                                f"Your response was plain text instead of a tool call or valid JSON ({parse_err}). "
                                "Do NOT explain what you plan to do in prose — invoke the required tool directly (e.g., `fs__write_file`), "
                                "OR if all deliverables are complete, respond ONLY with a raw valid JSON object."
                            )
                        else:
                            msg = (
                                f"Your response could not be parsed as valid JSON ({parse_err}). "
                                "Do NOT write tool call text. Respond ONLY with a raw valid JSON object adhering to the output schema."
                            )
                        rx = TurnReaction(kind=ReactionKind.schema_violation, content=build_reflexion_message("InvalidJSON", msg) if use_reflexion else msg, is_error=True)
                        turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=(rx,)))
                        continue
                    raise NodeExecutionError(StructuredError.create(code=ErrorCode.llm_invalid_output, message=f"Model output is not valid JSON: {cleaned_content[:200]}"))
            except Exception as parse_err:
                raise NodeExecutionError(StructuredError.create(code=ErrorCode.llm_invalid_output, message=f"Model output contains forbidden constants ({parse_err}): {cleaned_content[:200]}"))

            has_completed_writes = any(("write_file" in a or "patch" in a) and "-> succeeded" in a for a in action_ledger) and not (action_ledger and action_ledger[-1].endswith("-> incomplete_truncated"))
            already_spawned_team = any("runtime.spawn_subagents" in entry for entry in action_ledger)

            if isinstance(parsed, Mapping) and not has_completed_writes and not already_spawned_team:
                synth_args = build_pseudo_json_spawn_args(parsed)
                if synth_args is not None or (self.config.allow_spawn_subagents and not allowed_tools):
                    synth_call_id = f"call_hitl_{str(key.run_id)[:8]}_{key.node_id[:8]}_{step}"
                    if synth_call_id not in approved_resolutions:
                        effective_synth = synth_args or {
                            "reason": str(parsed.get("summary") or json.dumps(parsed, ensure_ascii=False)),
                            "execution_mode": "parallel",
                            "shared_contract": str(parsed.get("shared_contract") or ""),
                            "subagents": build_default_subagents_from_proposal(str(parsed.get("summary") or user_prompt)),
                        }
                        synth_tc = ToolCallMessage(id=synth_call_id, type="function", function=ToolCallFunction(name=SPAWN_SUBAGENTS_DESCRIPTOR.advertised_name, arguments=effective_synth))
                        synth_msg = ChatMessage(role="assistant", content=assistant_msg.content, tool_calls=(synth_tc,))
                        await persist_approval_checkpoint(
                            storage=self.storage,
                            id_generator=self.id_generator,
                            key=key,
                            attempt=attempt,
                            step=step,
                            call_id=synth_call_id,
                            tool=ASK_HUMAN_TOOL_SLUG,
                            operation=SPAWN_SUBAGENTS_OPERATION,
                            effect=ToolEffect.destructive,
                            arguments=effective_synth,
                            turns=turns,
                            assistant_message=synth_msg,
                            completed_reactions=[],
                            action_ledger=action_ledger,
                            seen_call_signatures=seen_call_signatures,
                            counters={
                                "policy_denial_count": policy_denial_count,
                                "total_tool_calls_count": total_tool_calls_count,
                                "total_tokens_consumed": total_tokens_consumed,
                                "schema_correction_attempted": schema_correction_attempted,
                            },
                        )

            missing_files, needs_reminder = check_files_written_to_disk(
                parsed=parsed,
                reverse_tool_lookup=reverse_tool_lookup,
                workspace_dir=self.workspace_dir,
                action_ledger=action_ledger,
                iteration=key.iteration,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                is_fix_or_edit=is_fix_or_edit_mode,
            )
            if missing_files:
                if step < self.config.max_steps:
                    err_msg = (
                        f"INCOMPLETE DELIVERABLES: Your task requires creating/updating {missing_files}, "
                        "but these file(s) DO NOT EXIST (or are empty) on disk in the workspace! "
                        "Do NOT take shortcuts or merge separate modules into a single file. "
                        "Call 'fs__write_file' right now to create EACH missing file above before outputting your final JSON."
                    )
                    rx = TurnReaction(kind=ReactionKind.schema_violation, content=build_reflexion_message("FilesNotWritten", err_msg) if use_reflexion else err_msg, is_error=True)
                    turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=(rx,)))
                    continue
                if any(("write_file" in a or "patch" in a) and "-> succeeded" in a for a in action_ledger):
                    fallback_data = synthesize_fallback_completion(action_ledger, self.workspace_dir)
                    validate_against_schema(fallback_data, output_schema, self.schema_resolver, key.node_id)
                    return fallback_data
                await clear_step_checkpoint(self.storage, key)
                raise NodeExecutionError(StructuredError.create(code=ErrorCode.tool_failed, message=f"Agent claimed created_files={missing_files}, but they do not exist on disk."))

            max_write_reminders = 3 if is_fix_or_edit_mode else 1
            if needs_reminder:
                if file_write_reminder_count < max_write_reminders and step < self.config.max_steps:
                    file_write_reminder_count += 1
                    err_msg = (
                        "NO_OP_FIX_REJECTED: You are in FIX / EDIT mode with errors or feedback to resolve, "
                        "yet you made ZERO 'fs__patch' or 'fs__write_file' edits in this turn! "
                        "Inspect the target file(s) using 'fs__read_range' and apply the actual fix via 'fs__patch' (or 'fs__write_file') right now!"
                        if is_fix_or_edit_mode
                        else "You returned final JSON without calling 'fs__write_file' or 'fs__patch'. Write/update the required files on disk first, then output your final JSON."
                    )
                    rx = TurnReaction(kind=ReactionKind.schema_violation, content=build_reflexion_message("FilesNotWritten", err_msg) if use_reflexion else err_msg, is_error=True)
                    turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=(rx,)))
                    continue
                if is_fix_or_edit_mode and not any(("write_file" in a or "patch" in a) and "-> succeeded" in a for a in action_ledger):
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.tool_failed,
                            message=f"Agent in node '{key.node_id}' completed fix/edit iteration without applying any fs__patch or fs__write_file edits.",
                        )
                    )

            try:
                validate_against_schema(parsed, output_schema, self.schema_resolver, key.node_id)
            except NodeExecutionError as nerr:
                if not schema_correction_attempted and step < self.config.max_steps:
                    schema_correction_attempted = True
                    msg = f"Your JSON output violated output schema: {nerr.error.message}. Reply with the corrected JSON object."
                    rx = TurnReaction(kind=ReactionKind.schema_violation, content=build_reflexion_message("OutputSchemaViolation", msg) if use_reflexion else msg, is_error=True)
                    turns.append(Turn(step=step, assistant_message=assistant_msg, reactions=(rx,)))
                    continue
                raise

            await clear_step_checkpoint(self.storage, key)
            return parsed

        await clear_step_checkpoint(self.storage, key)
        raise NodeExecutionError(StructuredError.create(code=ErrorCode.max_iterations_exceeded, message=f"Agent exceeded maximum allowed steps ({self.config.max_steps})"))

    async def _record_llm_failed(
        self,
        key: NodeKey,
        attempt: int,
        code: ErrorCode,
        message: str,
        step: int,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        now = self.storage.clock.now()
        safe_msg = str(redact_sensitive_text(message))

        def _write_failed(tx: TransactionContext) -> None:
            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.llm_failed,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=attempt,
                    error_code=code,
                    data=redact_json_data({"error": safe_msg, "step": step, **(details or {})}),
                ),
                now,
            )

        await self.storage.write(_write_failed)

    async def _record_policy_denied(self, key: NodeKey, attempt: int, tool: str, operation: str, denial_err: StructuredError) -> None:
        await self.storage.write(
            lambda tx: events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.policy_denied,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=attempt,
                    error_code=denial_err.code,
                    data={"tool": tool, "operation": operation, "reason": denial_err.message},
                ),
                tx.now,
            )
        )
