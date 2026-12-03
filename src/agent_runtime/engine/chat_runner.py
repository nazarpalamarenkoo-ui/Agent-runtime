from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import time
from typing import Any

from agent_runtime.common.ids import RunId
from agent_runtime.common.redaction import redact_sensitive_text
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.agent import LLMProfile
from agent_runtime.contracts.base import SpecId
from agent_runtime.engine.executors.factory import AdapterFactory, DEFAULT_PROVIDER_BASE_URLS
from agent_runtime.harness.builtins import _compact_json_schema
from agent_runtime.harness.guards import HarnessGuards
from agent_runtime.llm.contracts import (
    ChatMessage,
    LLMRequest,
    ToolDefinition,
)
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import projects as proj_repo

logger = logging.getLogger(__name__)

MAX_CHAT_STEPS = 12
MAX_TOOL_RESULT_CHARS = 12_000


def _resolve_chat_credential(
    provider: str,
    explicit_ref: str | None,
    runtime_home: Path | None,
    secret_store: SecretStore | None,
) -> str:
    if explicit_ref and explicit_ref.strip():
        return explicit_ref.strip()
    if runtime_home is not None and (runtime_home / "secrets_index.json").is_file():
        try:
            idx: dict[str, list[str]] = json.loads(
                (runtime_home / "secrets_index.json").read_text(encoding="utf-8")
            )
            p_low = provider.strip().lower()
            for c_ref, hosts in idx.items():
                if secret_store is not None and secret_store.get_secret(c_ref) is None:
                    continue
                if p_low in c_ref.lower() or any(p_low in h.lower() for h in hosts):
                    return c_ref
            for c_ref in idx:
                if secret_store is None or secret_store.get_secret(c_ref) is not None:
                    return c_ref
        except Exception:
            pass
    return "live_key"


def _extract_mcp_result_text(raw_res: Any) -> str:
    if isinstance(raw_res, str):
        return raw_res
    content = getattr(raw_res, "content", None)
    if isinstance(content, list):
        parts = []
        for item in content:
            txt = getattr(item, "text", None)
            if isinstance(txt, str):
                parts.append(txt)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "\n".join(parts)
    try:
        return json.dumps(raw_res, ensure_ascii=False, default=str)
    except Exception:
        return str(raw_res)


async def run_chat_turn(
    *,
    storage: Storage,
    thread_id: str,
    user_content: str,
    adapter_factory: AdapterFactory,
    secret_store: SecretStore | None = None,
    runtime_home: Path | None = None,
    mcp_manager: McpSessionManager | None = None,
) -> dict[str, Any]:
    """Persist user message, run agentic LLM turn (with optional MCP tools), persist assistant reply."""
    thread = await storage.read(lambda conn: proj_repo.get_chat_thread(conn, thread_id))
    if thread is None:
        raise ValueError(f"Chat thread '{thread_id}' not found")

    project = await storage.read(lambda conn: proj_repo.get_project(conn, thread["project_id"]))
    ws_path = Path(project["workspace_path"]).resolve() if (project and project["workspace_path"]) else None

    history = await storage.read(lambda conn: proj_repo.list_chat_messages(conn, thread_id, limit=40))
    now_iso = storage.clock.now().isoformat()

    user_msg_rec = await storage.write(
        lambda tx: proj_repo.append_chat_message(
            tx.conn,
            thread_id=thread_id,
            role="user",
            content=user_content,
            now_iso=now_iso,
        )
    )

    # Auto-title thread on first message
    if not history and thread["title"].strip().lower() in ("new chat", "untitled"):
        auto_title = user_content.strip().splitlines()[0][:52].strip()
        if auto_title:
            await storage.write(
                lambda tx: proj_repo.update_chat_thread(
                    tx.conn, thread_id, {"title": auto_title}, now_iso=now_iso
                )
            )

    provider = str(thread["provider"] or "groq").strip().lower()
    model = str(thread["model"] or "qwen/qwen3.8-27b").strip()
    cred_ref = _resolve_chat_credential(provider, thread.get("credentials_ref"), runtime_home, secret_store)

    llm_prof = LLMProfile(
        provider=SpecId(provider),
        model=model,
        credentials_ref=SpecId(cred_ref),
        base_url=DEFAULT_PROVIDER_BASE_URLS.get(provider),
        context_window=65536 if provider in ("gemini", "google") else 32768,
        reserved_response_tokens=4096,
    )
    adapter = adapter_factory(llm_prof)

    # Prepare optional MCP tools for this chat thread
    enabled_tool_slugs: list[str] = list(thread.get("tools") or [])
    tool_defs: list[ToolDefinition] = []
    tool_routing: dict[str, tuple[str, str]] = {}
    chat_run_id = RunId(f"chat_{thread_id}")

    if mcp_manager is not None and ws_path is not None and ws_path.is_dir() and enabled_tool_slugs:
        for slug in enabled_tool_slugs:
            if slug not in mcp_manager.recipes:
                continue
            try:
                session = await mcp_manager.get_or_create_session(
                    chat_run_id, slug, workspace_dir=ws_path
                )
                mcp_tools = await session.list_tools()
                for t_obj in mcp_tools:
                    op_name = str(getattr(t_obj, "name", "") or "")
                    if not op_name:
                        continue
                    adv_name = f"{slug}__{op_name}"
                    raw_desc = str(getattr(t_obj, "description", "") or "").strip()
                    first_para = raw_desc.split("\n\n", 1)[0].split("Args:", 1)[0].strip()
                    desc = " ".join(first_para.split())[:100]
                    raw_schema = getattr(t_obj, "inputSchema", None) or {"type": "object", "properties": {}}
                    compact_schema = _compact_json_schema(raw_schema)
                    schema = dict(compact_schema) if isinstance(compact_schema, dict) else raw_schema
                    tool_defs.append(
                        ToolDefinition(name=adv_name, description=desc, parameters=schema)
                    )
                    tool_routing[adv_name] = (slug, op_name)
            except Exception as exc:
                logger.warning("Chat MCP tool '%s' unavailable: %s", slug, exc)

    sys_parts = [
        "You are a helpful, direct engineering assistant inside Agent Runtime Workbench.",
        "Respond clearly in Markdown. When workspace tools are available, inspect files and run checks directly instead of guessing.",
    ]
    if ws_path is not None:
        sys_parts.append(f"Active workspace directory: {ws_path}")
    if thread.get("system_prompt"):
        sys_parts.append(str(thread["system_prompt"]).strip())

    messages: list[ChatMessage] = [ChatMessage(role="system", content="\n\n".join(sys_parts))]
    for prev in history[-20:]:
        role = prev["role"]
        if role in ("user", "assistant"):
            messages.append(ChatMessage(role=role, content=prev["content"]))
    messages.append(ChatMessage(role="user", content=user_content))

    tool_trace: list[dict[str, Any]] = []
    guards = HarnessGuards()
    final_text = ""

    for step in range(1, MAX_CHAT_STEPS + 1):
        allow_tools = bool(tool_defs) and step < MAX_CHAT_STEPS
        req = LLMRequest(
            model=model,
            messages=tuple(messages),
            tools=tuple(tool_defs) if allow_tools else (),
            max_tokens=4096,
            temperature=0.2,
        )
        resp = await asyncio.wait_for(adapter.generate(req), timeout=120.0)

        if not resp.tool_calls or not allow_tools:
            final_text = (resp.content or "").strip() or "(Empty response)"
            break

        messages.append(
            ChatMessage(
                role="assistant",
                content=resp.content,
                tool_calls=resp.tool_calls,
            )
        )

        for tc in resp.tool_calls:
            fn_name = tc.function.name
            args = dict(tc.function.arguments or {})
            t0 = time.monotonic()
            ok = True
            result_str = ""
            route = tool_routing.get(fn_name)
            if route is None or mcp_manager is None or ws_path is None:
                ok = False
                result_str = f"Error: Tool '{fn_name}' is not available."
                slug_lbl, op_lbl = fn_name, ""
            else:
                slug_lbl, op_lbl = route
                guard_err = guards.check_read_guard(slug_lbl, op_lbl, args)
                if guard_err is not None:
                    ok = False
                    result_str = guard_err
                else:
                    try:
                        session = await mcp_manager.get_or_create_session(
                            chat_run_id, slug_lbl, workspace_dir=ws_path
                        )
                        raw_res = await session.call_tool(op_lbl, args, timeout=90.0)
                        result_str = _extract_mcp_result_text(raw_res)
                        if "FILE_NOT_FOUND" in result_str:
                            result_str, _ = guards.record_error(slug_lbl, op_lbl, args, result_str)
                        else:
                            guards.record_success(slug_lbl, op_lbl, args)
                    except Exception as exc:
                        ok = False
                        result_str, _ = guards.record_error(slug_lbl, op_lbl, args, f"Tool error: {exc}")

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            safe_res = str(redact_sensitive_text(result_str))
            if len(safe_res) > MAX_TOOL_RESULT_CHARS:
                safe_res = safe_res[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]..."

            tool_trace.append(
                {
                    "tool": slug_lbl,
                    "operation": op_lbl or fn_name,
                    "ok": ok,
                    "elapsed_ms": elapsed_ms,
                    "args_preview": json.dumps(args, ensure_ascii=False)[:240],
                    "result_preview": safe_res[:360],
                }
            )
            messages.append(
                ChatMessage(
                    role="tool",
                    tool_call_id=tc.id,
                    content=safe_res,
                )
            )
    else:
        final_text = "Reached maximum tool steps for this turn. Ask me to continue if needed."

    reply_iso = storage.clock.now().isoformat()
    assistant_msg_rec = await storage.write(
        lambda tx: proj_repo.append_chat_message(
            tx.conn,
            thread_id=thread_id,
            role="assistant",
            content=final_text,
            tool_trace=tool_trace,
            now_iso=reply_iso,
        )
    )

    return {
        "ok": True,
        "thread_id": thread_id,
        "user_message": user_msg_rec,
        "assistant_message": assistant_msg_rec,
    }
