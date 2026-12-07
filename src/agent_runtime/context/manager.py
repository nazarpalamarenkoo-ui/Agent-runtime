import json
import math
import re
from typing import Any

from agent_runtime.common.redaction import redact_json_data, redact_sensitive_text
from agent_runtime.context.contracts import (
    CompiledContext,
    ContextBudgetConfig,
    ContextOverflowError,
    ContextUsageReport,
    EvidenceItem,
    ReactionKind,
    Turn,
    TurnReaction,
)
from agent_runtime.context.estimator import BYTES_PER_TOKEN, TokenEstimator
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.llm.contracts import ChatMessage, ToolDefinition


def sanitize_escape_tag(text: str, tag: str) -> str:
    """Case-insensitively neutralizes closing tag escape attempts."""
    pattern = re.compile(rf"<\s*/\s*{re.escape(tag)}\s*>", re.IGNORECASE)
    return pattern.sub(rf"<\\/{tag}>", text)


def truncate_text_slice_bytes(text: str, max_bytes: int, marker: str) -> str:
    raw_b = text.encode("utf-8")
    if len(raw_b) <= max_bytes:
        return text
    head_bytes = int(max_bytes * 0.65)
    tail_bytes = max_bytes - head_bytes
    head_text = raw_b[:head_bytes].decode("utf-8", errors="ignore")
    tail_text = raw_b[-tail_bytes:].decode("utf-8", errors="ignore")
    return head_text + marker + tail_text


def build_compacted_history_block(dropped_turns: list[Turn], max_bytes: int = 2400) -> str:
    """Build a structured <compacted_history> summary from older/dropped turns."""
    if not dropped_turns:
        return ""
    step_start = dropped_turns[0].step
    step_end = dropped_turns[-1].step
    modified_files: list[str] = []
    read_files: list[str] = []
    read_excerpts: dict[str, str] = {}
    missing_files: list[str] = []
    commands_run: list[str] = []
    recent_errors: list[str] = []

    for t in dropped_turns:
        reaction_by_id = {r.call_id: r for r in t.reactions if r.call_id is not None}
        for tc in t.assistant_message.tool_calls:
            fn = tc.function.name
            args = tc.function.arguments or {}
            rx = reaction_by_id.get(tc.id)
            status = "ERR" if (rx and rx.is_error) else "OK"
            if any(op in fn for op in ("write_file", "patch", "edit_lines", "delete_file", "move_file")):
                p = str(args.get("path") or args.get("file_path") or args.get("dst") or "").strip()
                if p:
                    if p not in modified_files:
                        modified_files.append(p)
                    if p in missing_files:
                        missing_files.remove(p)
            elif any(op in fn for op in ("read_range", "read_outline", "__read", ".read")):
                p = str(args.get("path") or args.get("file_path") or "").strip()
                if p:
                    if rx and rx.is_error and "FILE_NOT_FOUND" in (rx.content or ""):
                        if p not in missing_files and p not in modified_files:
                            missing_files.append(p)
                    elif rx and not rx.is_error:
                        if p not in read_files:
                            read_files.append(p)
                        excerpt = " ".join((rx.content or "").split())
                        if excerpt:
                            read_excerpts[p] = (
                                excerpt if len(excerpt) <= 320
                                else f"{excerpt[:180]} ...[middle omitted]... {excerpt[-120:]}"
                            )
            elif any(op in fn for op in ("shell_exec", "run_check", "proc_start")):
                cmd = str(args.get("command") or "").strip()
                if cmd:
                    commands_run.append(f"[{status}] {cmd[:90]}")
        for r in t.reactions:
            if r.is_error and r.content.strip():
                snippet = r.content.strip().replace("\n", " ")[:180]
                recent_errors.append(f"step {t.step} ({r.tool_name or r.kind.value}): {snippet}")

    lines = [
        f"<compacted_history steps=\"{step_start}..{step_end}\" omitted_turns=\"{len(dropped_turns)}\">"
    ]
    if modified_files:
        lines.append("Modified files: " + ", ".join(modified_files[-25:]))
    if read_files:
        lines.append("Previously read files: " + ", ".join(read_files[-20:]))
    if read_excerpts:
        lines.append("Retained excerpts from prior reads (use these facts; reread a targeted range only if needed):")
        for path, excerpt in list(read_excerpts.items())[-5:]:
            lines.append(f"- {path}: {excerpt}")
    if missing_files:
        lines.append("Missing on disk (create directly with fs__write_file): " + ", ".join(missing_files[-20:]))
    if commands_run:
        lines.append("Commands: " + " | ".join(commands_run[-8:]))
    if recent_errors:
        lines.append("Recent errors: " + " ; ".join(recent_errors[-3:]))
    lines.append("</compacted_history>")

    block = "\n".join(lines)
    if len(block.encode("utf-8")) > max_bytes:
        block = truncate_text_slice_bytes(
            block,
            max_bytes=max(256, max_bytes),
            marker="\n...[compacted_history truncated]...\n</compacted_history>",
        )
    return block


def compile_context(
    budget_config: ContextBudgetConfig,
    estimator: TokenEstimator,
    system_prompt: str,
    task_prompt: str,
    *,
    role_name: str = "",
    skills: tuple[str, ...] = (),
    node_input: Any = None,
    node_state_summary: str | None = None,
    evidence: tuple[EvidenceItem, ...] = (),
    turns: tuple[Turn, ...] = (),
    tools_def: tuple[ToolDefinition, ...] = (),
    append_state_as_trailing_message: bool = False,
) -> CompiledContext:
    bytes_rate = getattr(estimator, "bytes_per_token", BYTES_PER_TOKEN)

    # 1. Tool schemas must not exceed 1/3 of context window
    tool_tokens = estimator.estimate_tools(tools_def)
    if tool_tokens > budget_config.context_window // 3:
        raise ContextOverflowError(
            StructuredError.create(
                code=ErrorCode.context_overflow,
                message=f"MCP tool schemas occupy {tool_tokens} tokens, exceeding 1/3 limit of window ({budget_config.context_window}).",
            )
        )

    # 2. Budget calculation
    safety_margin = math.ceil(budget_config.context_window * budget_config.safety_margin_ratio)
    available_budget = (
        budget_config.context_window
        - budget_config.reserved_response_tokens
        - tool_tokens
        - safety_margin
    )

    if available_budget <= 0:
        raise ContextOverflowError(
            StructuredError.create(
                code=ErrorCode.context_overflow,
                message=f"Context budget exhausted: available={available_budget}.",
            )
        )

    # 3. System block (with secret redaction)
    safe_sys_prompt = str(redact_sensitive_text(system_prompt.strip()))
    sys_parts = [safe_sys_prompt]
    if role_name:
        sys_parts.append(f"Role: {role_name}")
    if skills:
        safe_skills = "\n\n".join(
            sanitize_escape_tag(str(redact_sensitive_text(s)), "untrusted_skills")
            for s in skills
        )
        sys_parts.append(f"<untrusted_skills>\n{safe_skills}\n</untrusted_skills>")

    full_system_text = "\n\n".join(sys_parts)
    sys_message = ChatMessage(role="system", content=full_system_text)
    system_tokens = estimator.estimate_message(sys_message)

    # 4. Task block (with input redaction)
    safe_task_prompt = str(redact_sensitive_text(task_prompt.strip()))
    user_task_parts = [safe_task_prompt]

    if node_input is not None:
        redacted_input = redact_json_data(node_input)
        raw_input = (
            json.dumps(redacted_input, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if not isinstance(redacted_input, str)
            else str(redacted_input)
        )
        # Cap <previous_node_data> to at most 30% of available window budget
        # so large inputs never trigger ContextOverflowError
        max_input_bytes = max(2048, int((available_budget * 0.30) * bytes_rate))
        if len(raw_input.encode("utf-8")) > max_input_bytes:
            raw_input = truncate_text_slice_bytes(
                raw_input,
                max_bytes=max_input_bytes,
                marker="\n...[previous_node_data truncated to fit context budget]...\n",
            )
        safe_input = sanitize_escape_tag(raw_input, "previous_node_data")
        user_task_parts.append(f"<previous_node_data>\n{safe_input}\n</previous_node_data>")

    trailing_state_msg: ChatMessage | None = None
    trailing_state_tokens = 0
    if node_state_summary:
        state_text = f"[Node Execution State: {node_state_summary}]"
        if append_state_as_trailing_message and turns:
            trailing_state_msg = ChatMessage(role="user", content=state_text)
            trailing_state_tokens = estimator.estimate_message(trailing_state_msg)
        else:
            user_task_parts.append(state_text)

    full_user_task_text = "\n\n".join(user_task_parts)
    max_task_bytes = max(2048, int(max(512, available_budget - system_tokens - trailing_state_tokens - 500) * bytes_rate))
    if len(full_user_task_text.encode("utf-8")) > max_task_bytes:
        full_user_task_text = truncate_text_slice_bytes(
            full_user_task_text,
            max_bytes=max_task_bytes,
            marker="\n...[task prompt truncated to fit context budget]...\n",
        )

    base_user_msg = ChatMessage(role="user", content=full_user_task_text)
    task_tokens = estimator.estimate_message(base_user_msg) + trailing_state_tokens

    # 5. Compact large file payloads in older tool calls (keep last 4 turns intact
    # so the agent remembers recently written code, function names, and interfaces)
    recent_keep_count = 4
    compact_cutoff = max(0, len(turns) - recent_keep_count)
    compacted_turns: list[Turn] = []
    for t_idx, t in enumerate(turns):
        if t_idx >= compact_cutoff:
            compacted_turns.append(t)
            continue
        new_tcs = []
        tc_compacted = False
        for tc in t.assistant_message.tool_calls:
            if any(op in tc.function.name for op in ("write_file", "patch", "edit_lines")):
                new_args = dict(tc.function.arguments)
                for heavy_key in ("content", "new_text", "old_text"):
                    val = new_args.get(heavy_key)
                    if isinstance(val, str) and len(val) > 1200:
                        new_args[heavy_key] = (
                            val[:400]
                            + f"\n... [persisted to disk ({len(val)} chars total)] ...\n"
                            + val[-200:]
                        )
                        tc_compacted = True
                if tc_compacted:
                    new_tcs.append(
                        tc.model_copy(
                            update={"function": tc.function.model_copy(update={"arguments": new_args})}
                        )
                    )
                else:
                    new_tcs.append(tc)
            else:
                new_tcs.append(tc)
        if tc_compacted:
            compacted_turns.append(
                Turn(
                    step=t.step,
                    assistant_message=t.assistant_message.model_copy(update={"tool_calls": tuple(new_tcs)}),
                    reactions=t.reactions,
                )
            )
        else:
            compacted_turns.append(t)

    latest_turn = compacted_turns[-1] if compacted_turns else None
    history_turns = tuple(compacted_turns[:-1]) if compacted_turns else ()

    def estimate_reactions_cost(reactions: tuple[TurnReaction, ...]) -> int:
        cost = 0
        for r in reactions:
            role = "tool" if r.call_id is not None else "user"
            cost += estimator.estimate_message(
                ChatMessage(
                    role=role,
                    tool_call_id=r.call_id if role == "tool" else None,
                    content=r.content,
                )
            )
        return cost

    mandatory_latest_tokens = 0
    if latest_turn:
        mandatory_latest_tokens += estimator.estimate_message(latest_turn.assistant_message)
        mandatory_latest_tokens += estimate_reactions_cost(latest_turn.reactions)

    mandatory_tokens = system_tokens + task_tokens + mandatory_latest_tokens

    # Emergency dynamic compaction of assistant_message args and text in the latest turn
    # (e.g., after writing a large file via fs__write_file — already persisted on disk)
    if mandatory_tokens > available_budget and latest_turn is not None:
        a_msg = latest_turn.assistant_message
        a_modified = False
        new_tcs = []
        for tc in a_msg.tool_calls:
            new_args = dict(tc.function.arguments)
            tc_mod = False
            for k, v in list(new_args.items()):
                if isinstance(v, str) and len(v) > 400:
                    new_args[k] = f"[{k} omitted from history to fit context budget ({len(v)} chars); persisted on disk]"
                    tc_mod = True
            if tc_mod:
                new_tcs.append(
                    tc.model_copy(
                        update={"function": tc.function.model_copy(update={"arguments": new_args})}
                    )
                )
                a_modified = True
            else:
                new_tcs.append(tc)

        new_content = a_msg.content
        if isinstance(new_content, str) and len(new_content) > 1200:
            new_content = truncate_text_slice_bytes(
                new_content,
                max_bytes=1200,
                marker="\n...[assistant text compacted to fit context budget]...\n",
            )
            a_modified = True

        if a_modified:
            new_a_msg = a_msg.model_copy(update={"content": new_content, "tool_calls": tuple(new_tcs)})
            latest_turn = Turn(
                step=latest_turn.step,
                assistant_message=new_a_msg,
                reactions=latest_turn.reactions,
            )
            mandatory_latest_tokens = estimator.estimate_message(
                latest_turn.assistant_message
            ) + estimate_reactions_cost(latest_turn.reactions)
            mandatory_tokens = system_tokens + task_tokens + mandatory_latest_tokens

    # Emergency dynamic compaction of latest turn reactions (split remaining budget)
    if mandatory_tokens > available_budget and latest_turn and latest_turn.reactions:
        available_for_reactions = available_budget - (
            system_tokens + task_tokens + estimator.estimate_message(latest_turn.assistant_message)
        )
        if available_for_reactions > 0:
            num_rx = len(latest_turn.reactions)
            per_rx_tokens = max(100, available_for_reactions // num_rx)
            per_rx_bytes = int(per_rx_tokens * bytes_rate)

            compressed_reactions = []
            for r in latest_turn.reactions:
                if len(r.content.encode("utf-8")) > per_rx_bytes:
                    marker = f"\n[... truncated; full payload {r.payload_id or 'none'} ...]\n"
                    truncated = truncate_text_slice_bytes(r.content, max_bytes=per_rx_bytes, marker=marker)
                    compressed_reactions.append(
                        TurnReaction(
                            call_id=r.call_id,
                            kind=r.kind,
                            tool_name=r.tool_name,
                            content=truncated,
                            is_error=r.is_error,
                            is_truncated=True,
                            payload_id=r.payload_id,
                        )
                    )
                else:
                    compressed_reactions.append(r)

            latest_turn = Turn(
                step=latest_turn.step,
                assistant_message=latest_turn.assistant_message,
                reactions=tuple(compressed_reactions),
            )
            mandatory_latest_tokens = estimator.estimate_message(
                latest_turn.assistant_message
            ) + estimate_reactions_cost(latest_turn.reactions)
            mandatory_tokens = system_tokens + task_tokens + mandatory_latest_tokens

    # If system+task exceed available budget on real windows (>= 2000 tokens),
    # drop <untrusted_skills> and compact system/task to fit instead of crashing the node.
    if (system_tokens + task_tokens) > available_budget and available_budget >= 2000:
        if skills:
            base_sys_parts = [safe_sys_prompt]
            if role_name:
                base_sys_parts.append(f"Role: {role_name}")
            full_system_text = "\n\n".join(base_sys_parts)
            sys_message = ChatMessage(role="system", content=full_system_text)
            system_tokens = estimator.estimate_message(sys_message)
            mandatory_tokens = system_tokens + task_tokens + mandatory_latest_tokens

        if (system_tokens + task_tokens) > available_budget:
            # First compact task_prompt to <= 30% of budget (at least 768 bytes)
            cap_task_bytes = max(768, int((available_budget * 0.30) * bytes_rate))
            if len(full_user_task_text.encode("utf-8")) > cap_task_bytes:
                full_user_task_text = truncate_text_slice_bytes(
                    full_user_task_text,
                    max_bytes=cap_task_bytes,
                    marker="\n...[task prompt compacted to fit context budget]...\n",
                )
                base_user_msg = ChatMessage(role="user", content=full_user_task_text)
                task_tokens = estimator.estimate_message(base_user_msg) + trailing_state_tokens

        if (system_tokens + task_tokens) > available_budget:
            # Then compact system_prompt so system + task fit with headroom
            allowed_sys_tokens = max(256, available_budget - task_tokens - 128)
            cap_sys_bytes = max(512, int(allowed_sys_tokens * bytes_rate))
            if len(full_system_text.encode("utf-8")) > cap_sys_bytes:
                full_system_text = truncate_text_slice_bytes(
                    full_system_text,
                    max_bytes=cap_sys_bytes,
                    marker="\n...[system prompt compacted to fit context budget]...\n",
                )
                sys_message = ChatMessage(role="system", content=full_system_text)
                system_tokens = estimator.estimate_message(sys_message)

        mandatory_tokens = system_tokens + task_tokens + mandatory_latest_tokens

    # If system+task fit but latest_turn still overflows (e.g., marker overhead),
    # move latest_turn into history_turns so it folds into <compacted_history>.
    if mandatory_tokens > available_budget and latest_turn is not None and (system_tokens + task_tokens) < available_budget:
        history_turns = (*history_turns, latest_turn)
        latest_turn = None
        mandatory_latest_tokens = 0
        mandatory_tokens = system_tokens + task_tokens

    if mandatory_tokens > available_budget:
        raise ContextOverflowError(
            StructuredError.create(
                code=ErrorCode.context_overflow,
                message=f"Mandatory context tokens ({mandatory_tokens}) exceed budget ({available_budget}).",
            )
        )

    # 6. Evidence selection: quota must not encroach on mandatory budget
    max_evidence_budget = max(
        0,
        min(
            math.floor(available_budget * budget_config.max_evidence_ratio),
            available_budget - mandatory_tokens,
        ),
    )
    selected_evidence: list[EvidenceItem] = []
    dropped_evidence_ids: list[str] = []
    evidence_tokens = 0

    sorted_evidence = sorted(evidence, key=lambda x: (-x.priority, x.id))
    seen_ids: set[str] = set()

    for item in sorted_evidence:
        if item.id in seen_ids:
            continue
        seen_ids.add(item.id)
        safe_content = sanitize_escape_tag(str(redact_sensitive_text(item.content)), "evidence")
        safe_source = sanitize_escape_tag(str(redact_sensitive_text(item.source)), "evidence").replace('"', "")
        rendered_block = f'<evidence id="{item.id}" source="{safe_source}">\n{safe_content}\n</evidence>'
        item_cost = estimator.estimate_text(rendered_block)

        if evidence_tokens + item_cost <= max_evidence_budget:
            selected_evidence.append(item)
            evidence_tokens += item_cost
        else:
            dropped_evidence_ids.append(item.id)

    if selected_evidence:
        ev_blocks = [
            f'<evidence id="{e.id}" source="{sanitize_escape_tag(str(redact_sensitive_text(e.source)), "evidence").replace(chr(34), "")}">\n{sanitize_escape_tag(str(redact_sensitive_text(e.content)), "evidence")}\n</evidence>'
            for e in selected_evidence
        ]
        user_task_parts.extend(ev_blocks)

    # 7. History compaction ladder
    remaining_history_budget = (
        available_budget
        - system_tokens
        - task_tokens
        - evidence_tokens
        - mandatory_latest_tokens
    )
    working_turns: list[Turn] = list(history_turns)
    turns_compressed_count = 0
    turns_dropped_count = 0

    def calculate_history_tokens(turns_list: list[Turn]) -> int:
        cost = 0
        for t in turns_list:
            cost += estimator.estimate_message(t.assistant_message)
            for r in t.reactions:
                role = "tool" if r.call_id is not None else "user"
                cost += estimator.estimate_message(
                    ChatMessage(
                        role=role,
                        tool_call_id=r.call_id if role == "tool" else None,
                        content=r.content,
                    )
                )
        return cost

    history_tokens = calculate_history_tokens(working_turns)

    # Step 1: Byte-truncate large tool results and tool_call arguments
    if history_tokens > remaining_history_budget and remaining_history_budget > 0:
        quarter_budget_bytes = int(max(100, remaining_history_budget // 4) * bytes_rate)
        for idx, t in enumerate(working_turns):
            new_reactions = []
            turn_modified = False

            new_tcs = []
            tc_modified = False
            for tc in t.assistant_message.tool_calls:
                new_args = {}
                for arg_k, arg_v in tc.function.arguments.items():
                    if isinstance(arg_v, str) and len(arg_v.encode("utf-8")) > quarter_budget_bytes:
                        new_args[arg_k] = truncate_text_slice_bytes(
                            arg_v,
                            max_bytes=quarter_budget_bytes,
                            marker="\n...[truncated in history]...\n",
                        )
                        tc_modified = True
                    else:
                        new_args[arg_k] = arg_v
                if tc_modified:
                    new_tcs.append(
                        tc.model_copy(
                            update={"function": tc.function.model_copy(update={"arguments": new_args})}
                        )
                    )
                else:
                    new_tcs.append(tc)

            new_assistant_msg = (
                t.assistant_message.model_copy(update={"tool_calls": tuple(new_tcs)})
                if tc_modified
                else t.assistant_message
            )
            if tc_modified:
                turn_modified = True
                turns_compressed_count += 1

            for r in t.reactions:
                if len(r.content.encode("utf-8")) > quarter_budget_bytes:
                    marker = f"\n[... truncated; full payload {r.payload_id or 'none'} ...]\n"
                    truncated = truncate_text_slice_bytes(r.content, max_bytes=quarter_budget_bytes, marker=marker)
                    new_reactions.append(
                        TurnReaction(
                            call_id=r.call_id,
                            kind=r.kind,
                            tool_name=r.tool_name,
                            content=truncated,
                            is_error=r.is_error,
                            is_truncated=True,
                            payload_id=r.payload_id,
                        )
                    )
                    turn_modified = True
                    turns_compressed_count += 1
                else:
                    new_reactions.append(r)
            if turn_modified:
                working_turns[idx] = Turn(
                    step=t.step,
                    assistant_message=new_assistant_msg,
                    reactions=tuple(new_reactions),
                )

        history_tokens = calculate_history_tokens(working_turns)

    # Step 2: Stub older turns
    if history_tokens > remaining_history_budget and len(working_turns) > 2:
        for idx in range(len(working_turns) - 2):
            t = working_turns[idx]
            stubbed = []
            for r in t.reactions:
                stub_text = f"[Result of tool '{r.tool_name or 'tool'}' omitted. Payload ID: {r.payload_id or 'none'}]"
                stubbed.append(
                    TurnReaction(
                        call_id=r.call_id,
                        kind=r.kind,
                        tool_name=r.tool_name,
                        content=stub_text,
                        is_error=r.is_error,
                        is_truncated=True,
                        payload_id=r.payload_id,
                    )
                )
            working_turns[idx] = Turn(
                step=t.step,
                assistant_message=t.assistant_message,
                reactions=tuple(stubbed),
            )
            turns_compressed_count += 1
        history_tokens = calculate_history_tokens(working_turns)

    # Step 2.5: Proactive compaction above 70% history budget (keep latest 6 turns)
    dropped_turn_objs: list[Turn] = []
    proactive_keep = 6
    if (
        len(working_turns) > proactive_keep
        and history_tokens > int(remaining_history_budget * 0.70)
    ):
        while len(working_turns) > proactive_keep and history_tokens > int(remaining_history_budget * 0.65):
            dropped_turn_objs.append(working_turns.pop(0))
            turns_dropped_count += 1
            history_tokens = calculate_history_tokens(working_turns)

    # Step 3: FIFO drop oldest turns when over budget
    notice_tokens = 0
    while history_tokens > remaining_history_budget and working_turns:
        dropped_turn_objs.append(working_turns.pop(0))
        turns_dropped_count += 1
        history_tokens = calculate_history_tokens(working_turns)

    compacted_history_msg: ChatMessage | None = None
    if turns_dropped_count > 0:
        max_summary_bytes = min(2400, max(320, int(max(128, remaining_history_budget * 0.15) * bytes_rate)))
        summary_block = build_compacted_history_block(dropped_turn_objs, max_bytes=max_summary_bytes)
        notice_text = (
            f"[Notice: {turns_dropped_count} earlier turn(s) omitted due to context budget]\n{summary_block}"
        )
        candidate_tokens = estimator.estimate_text(notice_text)
        # Only attach structured summary if it fits cleanly within the remaining prompt headroom
        max_headroom = max(0, (budget_config.context_window - budget_config.reserved_response_tokens) - (
            tool_tokens + system_tokens + task_tokens + evidence_tokens + history_tokens + mandatory_latest_tokens
        ) - 64)
        if candidate_tokens > max_headroom:
            notice_text = f"[Notice: {turns_dropped_count} earlier turn(s) omitted due to context budget]"
            candidate_tokens = estimator.estimate_text(notice_text)
        if append_state_as_trailing_message:
            compacted_history_msg = ChatMessage(role="user", content=notice_text)
            notice_tokens = estimator.estimate_message(compacted_history_msg)
        else:
            user_task_parts.append(notice_text)
            notice_tokens = candidate_tokens

    # 8. Render ChatMessage list
    final_user_message = ChatMessage(role="user", content="\n\n".join(user_task_parts))
    compiled_messages: list[ChatMessage] = [sys_message, final_user_message]
    if compacted_history_msg is not None:
        compiled_messages.append(compacted_history_msg)

    all_final_turns = working_turns + ([latest_turn] if latest_turn else [])
    for t in all_final_turns:
        compiled_messages.append(t.assistant_message)
        for r in t.reactions:
            role = "tool" if r.call_id is not None else "user"
            compiled_messages.append(
                ChatMessage(
                    role=role,
                    tool_call_id=r.call_id if role == "tool" else None,
                    content=r.content,
                )
            )
    if trailing_state_msg is not None:
        compiled_messages.append(trailing_state_msg)

    # 9. Hard final check: prompt must not encroach on reserved_response_tokens
    total_prompt_estimated = tool_tokens
    for m in compiled_messages:
        total_prompt_estimated += estimator.estimate_message(m)

    max_allowed_prompt_tokens = budget_config.context_window - budget_config.reserved_response_tokens
    if total_prompt_estimated > max_allowed_prompt_tokens:
        raise ContextOverflowError(
            StructuredError.create(
                code=ErrorCode.context_overflow,
                message=(
                    f"Final assertion failed: total prompt tokens ({total_prompt_estimated}) exceed "
                    f"effective window limit ({max_allowed_prompt_tokens})."
                ),
            )
        )

    report = ContextUsageReport(
        algorithm_version="v0",
        context_window=budget_config.context_window,
        available_budget=available_budget,
        system_tokens=system_tokens,
        task_tokens=task_tokens + notice_tokens,
        evidence_tokens=evidence_tokens,
        history_tokens=history_tokens + mandatory_latest_tokens,
        tool_definitions_tokens=tool_tokens,
        total_estimated_tokens=total_prompt_estimated,
        turns_compressed_count=turns_compressed_count,
        turns_dropped_count=turns_dropped_count,
        dropped_evidence_ids=tuple(dropped_evidence_ids),
    )

    return CompiledContext(messages=tuple(compiled_messages), report=report)
