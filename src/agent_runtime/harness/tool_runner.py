import asyncio
from collections.abc import Mapping
from datetime import timedelta
import difflib
import hashlib
import inspect
import json
import logging
from pathlib import Path
from typing import Any

from agent_runtime.common.ids import CallId, IdGenerator
from agent_runtime.common.redaction import redact_json_data
from agent_runtime.contracts.artifacts import ArtifactKind, ArtifactRecord
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import EventDraft, EventType, ToolResultData
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolCallStatus, ToolEffect
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.harness.contracts import HarnessConfig, Observation
from agent_runtime.harness.tools import ToolExecutionFailed, ToolExecutor
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import artifacts, events, memory as memory_repo, payloads, tool_calls
from agent_runtime.storage.writer import TransactionContext

logger = logging.getLogger(__name__)


async def execute_tool_step(
    *,
    storage: Storage,
    id_generator: IdGenerator,
    config: HarnessConfig,
    workspace_dir: Path | None,
    key: NodeKey,
    attempt: int,
    call_id: str,
    tool: str,
    operation: str,
    effect: ToolEffect,
    args: Mapping[str, Any],
    executor: ToolExecutor | None,
) -> Observation:
    typed_call_id = CallId(call_id)
    is_mutation = effect in (ToolEffect.write, ToolEffect.destructive)
    now = storage.clock.now()
    eff_timeout = max(float(config.tool_timeout_seconds), 130.0) if operation == "run_check" else float(config.tool_timeout_seconds)

    args_payload_id = id_generator.payload_id()
    args_payload = PayloadRecord(
        payload_id=args_payload_id,
        run_id=key.run_id,
        kind=PayloadKind.tool_args,
        content=redact_json_data(dict(args)),
        created_at=now,
        expires_at=now + timedelta(days=30),
    )
    await storage.write(lambda tx: payloads.insert_payload(tx.conn, args_payload))

    if executor is None:
        err = StructuredError.create(code=ErrorCode.tool_failed, message=f"No tool executor available for tool '{tool}'")
        await storage.write(
            lambda tx: events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.tool_failed,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=attempt,
                    error_code=err.code,
                    data=ToolResultData(call_id=typed_call_id, status=ToolCallStatus.failed, error=err),
                    payload_id=args_payload_id,
                ),
                tx.now,
            )
        )
        return Observation(call_id=call_id, tool=tool, operation=operation, success=False, error=err, payload_id=str(args_payload_id))

    before_text: str | None = None
    rel_target_path: str | None = None
    if is_mutation and workspace_dir is not None and isinstance(args.get("path"), str):
        rel_target_path = str(args["path"]).strip().replace("\\", "/").lstrip("./")
        ws_root = workspace_dir.resolve()
        try:
            cand_file = (ws_root / rel_target_path).resolve()
            if cand_file.is_relative_to(ws_root):
                if operation == "write_file":
                    def _check_parallel_owner(conn) -> str | None:
                        cur = conn.execute(
                            """
                            SELECT a.node_id
                            FROM artifacts a
                            JOIN node_executions n
                              ON n.run_id = a.run_id AND n.node_id = a.node_id AND n.iteration = a.iteration
                            WHERE a.run_id = ? AND a.iteration = ? AND LOWER(a.relative_path) = ?
                              AND a.node_id != ? AND n.status = 'running'
                            LIMIT 1;
                            """,
                            (str(key.run_id), key.iteration, rel_target_path.lower(), str(key.node_id)),
                        )
                        row = cur.fetchone()
                        return str(row[0]) if row else None

                    active_owner = await storage.read(_check_parallel_owner)
                    if active_owner is not None:
                        conflict_err = StructuredError.create(
                            code=ErrorCode.policy_denied,
                            message=(
                                f"[Parallel FileOwnership Guard]: File '{rel_target_path}' is currently being written by "
                                f"parallel node '{active_owner}'. Do not overwrite files owned by another active specialist!"
                            ),
                        )
                        return Observation(
                            call_id=call_id,
                            tool=tool,
                            operation=operation,
                            success=False,
                            error=conflict_err,
                            payload_id=str(args_payload_id),
                        )

                if cand_file.is_file() and cand_file.stat().st_size <= 512 * 1024:
                    before_text = cand_file.read_text(encoding="utf-8", errors="replace")
                    bak_file = ws_root / ".agent_memory" / "backups" / f"{rel_target_path}.bak"
                    bak_file.parent.mkdir(parents=True, exist_ok=True)
                    bak_file.write_text(before_text, encoding="utf-8")
        except Exception:
            pass

    ensure_fn = getattr(executor, "ensure_ready", None)
    if callable(ensure_fn):
        try:
            res = ensure_fn(tool)
            if inspect.isawaitable(res):
                await res
        except Exception as startup_err:
            err = StructuredError.create(
                code=ErrorCode.tool_failed,
                message=f"Failed to ensure MCP session for '{tool}': {startup_err}",
            )
            await storage.write(
                lambda tx: events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.tool_failed,
                        run_id=key.run_id,
                        node_id=key.node_id,
                        iteration=key.iteration,
                        attempt=attempt,
                        error_code=err.code,
                        data=ToolResultData(call_id=typed_call_id, status=ToolCallStatus.failed, error=err),
                        payload_id=args_payload_id,
                    ),
                    tx.now,
                )
            )
            return Observation(call_id=call_id, tool=tool, operation=operation, success=False, error=err, payload_id=str(args_payload_id))

    if is_mutation:
        call_rec = ToolCallRecord(
            call_id=typed_call_id,
            run_id=key.run_id,
            node_id=key.node_id,
            iteration=key.iteration,
            attempt=attempt,
            tool=tool,
            operation=operation,
            effect=effect,
            status=ToolCallStatus.intent,
            intent_at=now,
            args_payload_id=args_payload_id,
        )
        await tool_calls.record_tool_intent(storage.writer, call_rec, now=now, args_payload=None)

    try:
        async with asyncio.timeout(eff_timeout):
            raw_result = await executor.execute(typed_call_id, tool, operation, dict(args))

    except TimeoutError:
        err = StructuredError.create(
            code=ErrorCode.tool_failed,
            message=f"Tool '{tool}.{operation}' timed out after {eff_timeout}s",
        )
        if not is_mutation:
            await storage.write(
                lambda tx: events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.tool_failed,
                        run_id=key.run_id,
                        node_id=key.node_id,
                        iteration=key.iteration,
                        attempt=attempt,
                        error_code=err.code,
                        data=ToolResultData(call_id=typed_call_id, status=ToolCallStatus.failed, error=err),
                        payload_id=args_payload_id,
                    ),
                    tx.now,
                )
            )
            return Observation(call_id=call_id, tool=tool, operation=operation, success=False, error=err, payload_id=str(args_payload_id))
        raise NodeExecutionError(
            StructuredError.create(
                code=ErrorCode.tool_failed,
                message=f"Mutation tool '{tool}.{operation}' timed out; outcome unknown (intent preserved).",
            )
        )

    except ToolExecutionFailed as tef:
        err = StructuredError.create(code=ErrorCode.tool_failed, message=str(tef))
        if is_mutation:
            await tool_calls.record_tool_failure(storage.writer, typed_call_id, err, now=storage.clock.now())
        else:
            await storage.write(
                lambda tx: events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.tool_failed,
                        run_id=key.run_id,
                        node_id=key.node_id,
                        iteration=key.iteration,
                        attempt=attempt,
                        error_code=err.code,
                        data=ToolResultData(call_id=typed_call_id, status=ToolCallStatus.failed, error=err),
                        payload_id=args_payload_id,
                    ),
                    tx.now,
                )
            )
        return Observation(call_id=call_id, tool=tool, operation=operation, success=False, error=err, payload_id=str(args_payload_id))

    except Exception as exc:
        err = StructuredError.create(code=ErrorCode.tool_failed, message=f"Tool '{tool}.{operation}' crashed: {exc}")
        if is_mutation:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"Mutation tool '{tool}.{operation}' crashed with unknown state: {exc}",
                )
            ) from exc
        await storage.write(
            lambda tx: events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.tool_failed,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=attempt,
                    error_code=err.code,
                    data=ToolResultData(call_id=typed_call_id, status=ToolCallStatus.failed, error=err),
                    payload_id=args_payload_id,
                ),
                tx.now,
            )
        )
        return Observation(call_id=call_id, tool=tool, operation=operation, success=False, error=err, payload_id=str(args_payload_id))

    res_payload_id = id_generator.payload_id()
    now_res = storage.clock.now()
    redacted_content = redact_json_data(raw_result if isinstance(raw_result, dict | list) else {"data": raw_result})
    raw_json = json.dumps(redacted_content, ensure_ascii=False)
    size_bytes = len(raw_json.encode("utf-8"))

    res_payload = PayloadRecord(
        payload_id=res_payload_id,
        run_id=key.run_id,
        kind=PayloadKind.tool_result,
        content=redacted_content,
        created_at=now_res,
        expires_at=now_res + timedelta(days=30),
    )

    is_truncated = False
    data_to_return = raw_result

    if size_bytes > config.max_observation_bytes:
        is_truncated = True
        marker = f"\n[... [TRUNCATED] observation truncated at {config.max_observation_bytes}B; full payload {res_payload_id} ...]\n"
        if isinstance(raw_result, str):
            half = config.max_observation_bytes // 2
            data_to_return = raw_result[:half] + marker + raw_result[-half:]
        else:
            truncated_text = raw_json[: config.max_observation_bytes // 2] + "... [TRUNCATED]"
            data_to_return = {
                "truncated_result": truncated_text,
                "original_bytes": size_bytes,
                "payload_id": str(res_payload_id),
            }

    if is_mutation:
        await tool_calls.record_tool_result(
            storage.writer,
            typed_call_id,
            now=now_res,
            result_payload=res_payload,
        )
    else:
        def _write_read_result(tx: TransactionContext) -> None:
            payloads.insert_payload(tx.conn, res_payload)
            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.tool_result,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=attempt,
                    data=ToolResultData(
                        call_id=typed_call_id,
                        status=ToolCallStatus.succeeded,
                        result_payload_id=res_payload_id,
                        error=None,
                    ),
                    payload_id=res_payload_id,
                ),
                now_res,
            )

        await storage.write(_write_read_result)

    if is_mutation and workspace_dir is not None and rel_target_path:
        candidate_file = (workspace_dir / rel_target_path).resolve()
        if candidate_file.is_file():
            try:
                raw_file_bytes = candidate_file.read_bytes()
                file_sha256 = hashlib.sha256(raw_file_bytes).hexdigest()
                after_text = raw_file_bytes.decode("utf-8", errors="replace")
                diff_lines = list(
                    difflib.unified_diff(
                        (before_text or "").splitlines(),
                        after_text.splitlines(),
                        fromfile=f"a/{rel_target_path}" if before_text is not None else "/dev/null",
                        tofile=f"b/{rel_target_path}",
                        lineterm="",
                        n=3,
                    )
                )
                diff_text = "\n".join(diff_lines[:300])
                added_cnt = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
                removed_cnt = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))

                art_kind = ArtifactKind.patch if operation == "patch" else ArtifactKind.file
                art_record = ArtifactRecord(
                    artifact_id=id_generator.artifact_id(),
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    kind=art_kind,
                    relative_path=rel_target_path,
                    size_bytes=len(raw_file_bytes),
                    sha256=file_sha256,
                    created_at=now_res,
                    validation={
                        "diff": diff_text[:12000],
                        "added_lines": added_cnt,
                        "removed_lines": removed_cnt,
                        "has_backup": before_text is not None,
                    },
                )
                await storage.write(lambda tx: artifacts.insert_artifact(tx.conn, art_record))
                await asyncio.to_thread(memory_repo.update_workspace_code_notes, workspace_dir, rel_target_path)
            except Exception as art_exc:
                logger.debug("Could not record artifact or code note for '%s': %s", rel_target_path, art_exc)

    return Observation(
        call_id=call_id,
        tool=tool,
        operation=operation,
        success=True,
        data=data_to_return,
        is_truncated=is_truncated,
        size_bytes=size_bytes,
        payload_id=str(res_payload_id),
    )