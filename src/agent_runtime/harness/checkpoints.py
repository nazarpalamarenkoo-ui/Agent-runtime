from collections.abc import Mapping, Sequence
from datetime import timedelta
import json
import sqlite3
from typing import Any

from agent_runtime.common.ids import IdGenerator, PayloadId
from agent_runtime.common.redaction import redact_json_data
from agent_runtime.context.contracts import Turn, TurnReaction
from agent_runtime.contracts.events import EventDraft, EventType
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.contracts import ApprovalRequiredError
from agent_runtime.llm.contracts import ChatMessage
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events, payloads
from agent_runtime.storage.writer import TransactionContext


async def load_approval_resume_state(
    storage: Storage,
    key: NodeKey,
    attempt: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    def _query(conn: sqlite3.Connection) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
        evs = events.events_after(conn, key.run_id, after_seq=0, limit=100000)
        node_evs = [
            e for e in evs
            if e.node_id == key.node_id and e.iteration == key.iteration and e.attempt == attempt
        ]
        approved_resolutions: dict[str, dict[str, Any]] = {}
        last_req_payload_id: PayloadId | None = None
        last_req_call_id: str | None = None

        for e in node_evs:
            if e.type == EventType.approval_requested and isinstance(e.data, Mapping):
                c_id = e.data.get("call_id")
                if isinstance(c_id, str):
                    last_req_call_id = c_id
                if e.payload_id is not None:
                    last_req_payload_id = e.payload_id
            elif e.type == EventType.approval_approved and isinstance(e.data, Mapping):
                merged_app_data = dict(e.data)
                if e.payload_id is not None:
                    app_pay = payloads.get_payload(conn, e.payload_id)
                    if app_pay is not None and isinstance(app_pay.content, Mapping):
                        merged_app_data.update(app_pay.content)
                c_id = merged_app_data.get("call_id")
                effective_cid = str(c_id) if (isinstance(c_id, str) and c_id) else last_req_call_id
                if effective_cid is not None:
                    approved_resolutions[effective_cid] = merged_app_data

        cp_data: dict[str, Any] | None = None
        if (
            last_req_payload_id is not None
            and last_req_call_id is not None
            and last_req_call_id in approved_resolutions
        ):
            rec = payloads.get_payload(conn, last_req_payload_id)
            if rec is not None and isinstance(rec.content, dict):
                if rec.content.get("type") == "approval_checkpoint":
                    cp_data = rec.content

        return approved_resolutions, cp_data

    return await storage.read(_query)


async def persist_approval_checkpoint(
    *,
    storage: Storage,
    id_generator: IdGenerator,
    key: NodeKey,
    attempt: int,
    step: int,
    call_id: str,
    tool: str,
    operation: str,
    effect: ToolEffect,
    arguments: Mapping[str, Any],
    turns: Sequence[Turn],
    assistant_message: ChatMessage,
    completed_reactions: Sequence[TurnReaction],
    action_ledger: Sequence[str],
    seen_call_signatures: Mapping[str, int],
    counters: Mapping[str, Any],
) -> None:
    cp_payload_id = id_generator.payload_id()
    now_req = storage.clock.now()
    redacted_args = redact_json_data(dict(arguments))
    cp_content = redact_json_data({
        "type": "approval_checkpoint",
        "step": step,
        "turns": [t.model_dump(mode="json") for t in turns],
        "assistant_message": assistant_message.model_dump(mode="json"),
        "completed_reactions": [r.model_dump(mode="json") for r in completed_reactions],
        "action_ledger": list(action_ledger),
        "seen_call_signatures": dict(seen_call_signatures),
        "counters": dict(counters),
        "pending_approval": {
            "call_id": call_id,
            "tool": tool,
            "operation": operation,
            "effect": effect.value,
            "arguments": redacted_args,
        },
    })

    args_bytes = len(json.dumps(redacted_args, ensure_ascii=False).encode("utf-8"))
    compact_event_data: dict[str, Any] = {
        "call_id": call_id,
        "tool": tool,
        "operation": operation,
        "effect": effect.value,
        "step": step,
    }
    if args_bytes <= 2048:
        compact_event_data["arguments"] = redacted_args
    else:
        compact_event_data["arguments_in_payload"] = True

    def _write_req(tx: TransactionContext) -> None:
        payloads.insert_payload(
            tx.conn,
            PayloadRecord(
                payload_id=cp_payload_id,
                run_id=key.run_id,
                kind=PayloadKind.tool_args,
                content=cp_content,
                created_at=now_req,
                expires_at=now_req + timedelta(days=30),
            ),
        )
        events.insert_event(
            tx.conn,
            EventDraft(
                type=EventType.approval_requested,
                run_id=key.run_id,
                node_id=key.node_id,
                iteration=key.iteration,
                attempt=attempt,
                payload_id=cp_payload_id,
                data=compact_event_data,
            ),
            now_req,
        )

    await storage.write(_write_req)
    raise ApprovalRequiredError(
        call_id=call_id,
        tool=tool,
        operation=operation,
        effect=effect,
        arguments=arguments,
        checkpoint_payload_id=cp_payload_id,
    )


async def save_step_checkpoint(
    *,
    storage: Storage,
    key: NodeKey,
    step_index: int,
    turns: Sequence[Turn],
    action_ledger: Sequence[str],
    seen_call_signatures: Mapping[str, int],
    counters: Mapping[str, Any],
) -> None:
    """Persist step-level harness state so a node can resume from step_index + 1."""
    now_iso = storage.clock.now().isoformat()
    turns_json = json.dumps(
        redact_json_data([t.model_dump(mode="json") for t in turns]),
        ensure_ascii=False,
    )
    ledger_json = json.dumps(list(action_ledger), ensure_ascii=False)
    sigs_json = json.dumps(dict(seen_call_signatures), ensure_ascii=False)
    counters_json = json.dumps(dict(counters), ensure_ascii=False)

    def _upsert(tx: TransactionContext) -> None:
        tx.conn.execute(
            """
            INSERT OR REPLACE INTO harness_checkpoints (
                run_id, node_id, iteration, step_index,
                turns_json, action_ledger_json, seen_signatures_json, counters_json,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(key.run_id),
                key.node_id,
                int(key.iteration),
                int(step_index),
                turns_json,
                ledger_json,
                sigs_json,
                counters_json,
                now_iso,
            ),
        )

    await storage.write(_upsert)


async def load_step_checkpoint(
    storage: Storage,
    key: NodeKey,
) -> dict[str, Any] | None:
    """Load latest step-level checkpoint for (run_id, node_id, iteration), if any."""

    def _query(conn: sqlite3.Connection) -> dict[str, Any] | None:
        try:
            row = conn.execute(
                """
                SELECT step_index, turns_json, action_ledger_json, seen_signatures_json, counters_json, updated_at
                FROM harness_checkpoints
                WHERE run_id = ? AND node_id = ? AND iteration = ?
                """,
                (str(key.run_id), key.node_id, int(key.iteration)),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        if row is None:
            return None
        return {
            "step_index": int(row[0]),
            "turns": json.loads(row[1]),
            "action_ledger": json.loads(row[2]),
            "seen_call_signatures": json.loads(row[3]),
            "counters": json.loads(row[4]),
            "updated_at": str(row[5]),
        }

    return await storage.read(_query)


async def clear_step_checkpoint(storage: Storage, key: NodeKey) -> None:
    """Remove step-level checkpoint once node completes cleanly."""

    def _delete(tx: TransactionContext) -> None:
        try:
            tx.conn.execute(
                "DELETE FROM harness_checkpoints WHERE run_id = ? AND node_id = ? AND iteration = ?",
                (str(key.run_id), key.node_id, int(key.iteration)),
            )
        except sqlite3.OperationalError:
            pass

    await storage.write(_delete)