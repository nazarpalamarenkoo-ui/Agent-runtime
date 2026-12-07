from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import timedelta
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse

import httpx

from agent_runtime.common.ids import CallId, IdGenerator
from agent_runtime.common.redaction import redact_json_data
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import EventDraft, EventType
from agent_runtime.contracts.nodes import (
    CodeNode,
    ForEachNode,
    HttpNode,
    HumanGateNode,
    McpCallNode,
)
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.harness.contracts import ApprovalRequiredError
from agent_runtime.mcp.executor import McpToolExecutor
from agent_runtime.mcp.job_object import WindowsJobObject
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events, payloads
from agent_runtime.validation.schema_resolver import SchemaResolver

_TEMPLATE_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_.\-\[\]]+)\s*\}\}")
_MISSING_TEMPLATE_VALUE = object()


class TemplateResolutionError(ValueError):
    """A required node template path is absent from its incoming payload."""


def _resolve_dotted_path(root: Any, path: str) -> Any:
    """Resolves dotted path like 'input.user.id' or 'items.0.name' against a dict/list."""
    parts = [p for p in path.strip().split(".") if p]
    if parts and parts[0] in ("input", "prev", "data"):
        # Allow both {{ input.foo }} and {{ foo }}
        if isinstance(root, Mapping) and parts[0] not in root:
            parts = parts[1:]
    cur = root
    for part in parts:
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, (list, tuple)) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return _MISSING_TEMPLATE_VALUE
        else:
            return _MISSING_TEMPLATE_VALUE
    return cur


def render_template_value(value: Any, context: Any, *, strict: bool = False) -> Any:
    """Recursively interpolate ``{{ path }}``; strict mode rejects missing paths."""
    if isinstance(value, str):
        full_match = _TEMPLATE_VAR_RE.fullmatch(value.strip())
        if full_match:
            path = full_match.group(1)
            resolved = _resolve_dotted_path(context, path)
            if resolved is _MISSING_TEMPLATE_VALUE:
                if strict:
                    raise TemplateResolutionError(f"Required template value '{{{{ {path} }}}}' was not found")
                return value
            if strict and resolved is None:
                raise TemplateResolutionError(f"Required template value '{{{{ {path} }}}}' resolved to null")
            return resolved

        def _repl(m: re.Match[str]) -> str:
            path = m.group(1)
            resolved = _resolve_dotted_path(context, path)
            if resolved is _MISSING_TEMPLATE_VALUE:
                if strict:
                    raise TemplateResolutionError(f"Required template value '{{{{ {path} }}}}' was not found")
                return m.group(0)
            if strict and resolved is None:
                raise TemplateResolutionError(f"Required template value '{{{{ {path} }}}}' resolved to null")
            if isinstance(resolved, (dict, list)):
                return json.dumps(resolved, ensure_ascii=False)
            return str(resolved)

        return _TEMPLATE_VAR_RE.sub(_repl, value)

    if isinstance(value, Mapping):
        return {k: render_template_value(v, context, strict=strict) for k, v in value.items()}
    if isinstance(value, list):
        return [render_template_value(v, context, strict=strict) for v in value]
    if isinstance(value, tuple):
        return [render_template_value(v, context, strict=strict) for v in value]
    return value


class HttpNodeExecutor:
    """Deterministic n8n-style HTTP request node (no LLM required)."""

    def __init__(
        self,
        node_spec: HttpNode,
        *,
        secret_store: SecretStore | None = None,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.secret_store = secret_store
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        url = str(render_template_value(self.node_spec.url, input_data)).strip()
        parsed_url = urlparse(url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.policy_denied,
                    message=f"HttpNode '{key.node_id}' invalid URL '{url}': only http/https allowed.",
                )
            )

        headers = {
            str(k): str(render_template_value(v, input_data))
            for k, v in self.node_spec.headers.items()
        }
        query_params = {
            str(k): str(render_template_value(v, input_data))
            for k, v in self.node_spec.query_params.items()
        }
        body = render_template_value(self.node_spec.body, input_data)

        if self.node_spec.credentials_ref is not None:
            if self.secret_store is None:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"HttpNode '{key.node_id}' requires SecretStore for credentials_ref '{self.node_spec.credentials_ref}'.",
                    )
                )
            entry = self.secret_store.get_secret(self.node_spec.credentials_ref)
            if entry is None:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.policy_denied,
                        message=f"Secret '{self.node_spec.credentials_ref}' not found.",
                    )
                )
            host = (parsed_url.hostname or "").lower()
            if host not in entry.allowed_hosts:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.policy_denied,
                        message=f"Host '{host}' is not allowed for secret '{self.node_spec.credentials_ref}'.",
                    )
                )
            headers.setdefault("Authorization", f"Bearer {entry.secret.get_secret_value().strip()}")

        try:
            async with httpx.AsyncClient(timeout=float(self.node_spec.timeout_seconds), follow_redirects=True) as client:
                req_kwargs: dict[str, Any] = {
                    "headers": headers,
                    "params": query_params or None,
                }
                if body is not None and self.node_spec.method in ("POST", "PUT", "PATCH", "DELETE"):
                    if isinstance(body, (dict, list)):
                        req_kwargs["json"] = body
                    else:
                        req_kwargs["content"] = str(body).encode("utf-8")
                resp = await client.request(self.node_spec.method, url, **req_kwargs)
        except httpx.TimeoutException as exc:
            raise NodeExecutionError(
                StructuredError.create(code=ErrorCode.tool_failed, message=f"HTTP request timed out: {exc}", retryable=True)
            ) from exc
        except httpx.HTTPError as exc:
            raise NodeExecutionError(
                StructuredError.create(code=ErrorCode.tool_failed, message=f"HTTP request failed: {exc}", retryable=True)
            ) from exc

        try:
            parsed_body: Any = resp.json()
        except Exception:
            parsed_body = resp.text[:32_000]

        result = {
            "status_code": resp.status_code,
            "ok": 200 <= resp.status_code < 300,
            "url": str(resp.url),
            "headers": dict(resp.headers),
            "body": parsed_body,
        }
        if self.node_spec.fail_on_error_status and not result["ok"]:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"HttpNode '{key.node_id}' received HTTP {resp.status_code}: {str(parsed_body)[:400]}",
                    retryable=resp.status_code >= 500 or resp.status_code == 429,
                )
            )

        validate_against_schema(result, self.node_spec.output_schema, self.schema_resolver, key.node_id)
        return result


class McpCallNodeExecutor:
    """Deterministic 1-shot MCP tool call node (no LLM required)."""

    def __init__(
        self,
        node_spec: McpCallNode,
        *,
        mcp_manager: McpSessionManager | None,
        workspace_dir: Path | None = None,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.mcp_manager = mcp_manager
        self.workspace_dir = workspace_dir
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        if self.mcp_manager is None:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"McpCallNode '{key.node_id}' requires an active McpSessionManager.",
                )
            )
        recipe_map = {k: v.recipe for k, v in self.mcp_manager.recipes.items()}
        if self.node_spec.tool not in recipe_map:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.policy_denied,
                    message=f"MCP tool '{self.node_spec.tool}' is not registered in mcp_servers.json.",
                )
            )

        try:
            rendered_args = render_template_value(dict(self.node_spec.arguments), input_data, strict=True)
        except TemplateResolutionError as exc:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=(
                        f"McpCallNode '{key.node_id}' could not resolve its arguments: {exc}. "
                        "Check the incoming node output and use the correct template path. "
                        "The MCP tool was not called."
                    ),
                )
            ) from exc
        if not isinstance(rendered_args, Mapping):
            rendered_args = {}

        mgr = self.mcp_manager
        ws_dir = self.workspace_dir
        executor = McpToolExecutor(
            lambda slug: mgr.get_or_create_session(key.run_id, slug, workspace_dir=ws_dir),
            recipe_map,
        )
        call_id = CallId(f"mcpnode_{key.node_id}_{key.iteration}_{attempt}")
        try:
            async with asyncio.timeout(float(self.node_spec.timeout_seconds)):
                raw = await executor.execute(call_id, self.node_spec.tool, self.node_spec.operation, dict(rendered_args))
        except TimeoutError as exc:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"McpCallNode '{key.node_id}' ({self.node_spec.tool}.{self.node_spec.operation}) timed out.",
                )
            ) from exc
        except Exception as exc:
            raise NodeExecutionError(
                StructuredError.create(code=ErrorCode.tool_failed, message=f"McpCallNode failed: {exc}")
            ) from exc

        parsed_data: Any = raw
        if isinstance(raw, str):
            try:
                parsed_data = json.loads(raw)
            except Exception:
                parsed_data = raw

        if self.node_spec.operation == "run_check" and isinstance(parsed_data, Mapping):
            status = str(parsed_data.get("status", "")).lower()
            if status and status != "ok":
                arguments = dict(rendered_args)
                command = str(arguments.get("command", "<unknown>"))
                command_args = arguments.get("args", [])
                cwd = str(arguments.get("cwd", "."))
                exit_code = parsed_data.get("exit_code")
                reason = parsed_data.get("error") or parsed_data.get("stderr") or parsed_data.get("stdout")
                reason_text = str(reason or "No command output was returned.").strip()
                if len(reason_text) > 300:
                    reason_text = reason_text[-300:]
                message = (
                    f"Command {command} {command_args} failed in '{cwd}' "
                    f"(status={status}, exit_code={exit_code}): {reason_text}"
                )
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.tool_failed,
                        message=message,
                        details={
                            "operation": "run_check",
                            "command": command,
                            "args": command_args,
                            "cwd": cwd,
                            "status": status,
                            "exit_code": exit_code,
                            "stdout": str(parsed_data.get("stdout", ""))[-1000:],
                            "stderr": str(parsed_data.get("stderr", ""))[-1000:],
                            "error": str(parsed_data.get("error", ""))[-1000:],
                        },
                    )
                )

        result = {
            "tool": self.node_spec.tool,
            "operation": self.node_spec.operation,
            "result": parsed_data,
        }
        validate_against_schema(result, self.node_spec.output_schema, self.schema_resolver, key.node_id)
        return result


def _run_sandboxed_script_sync(
    *,
    language: str,
    script: str,
    input_data: Any,
    workspace_dir: Path | None,
    timeout_seconds: float,
) -> Any:
    if language == "python":
        wrapper = (
            "import json, sys\n"
            "input_data = json.loads(sys.stdin.read() or 'null')\n"
            "result = None\n"
            f"{script}\n"
            "if result is not None:\n"
            "    print(json.dumps(result, ensure_ascii=False))\n"
        )
        argv = [sys.executable, "-c", wrapper]
    else:
        node_bin = shutil.which("node.exe") or shutil.which("node")
        if not node_bin:
            raise RuntimeError("Node.js binary not found on PATH for CodeNode(language='node')")
        wrapper = (
            "const fs = require('fs');\n"
            "const raw = fs.readFileSync(0, 'utf8');\n"
            "const input_data = raw ? JSON.parse(raw) : null;\n"
            "let result = null;\n"
            f"{script}\n"
            "if (result !== null && result !== undefined) console.log(JSON.stringify(result));\n"
        )
        argv = [node_bin, "-e", wrapper]

    cwd = str(workspace_dir.resolve()) if (workspace_dir and workspace_dir.is_dir()) else None
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    job: WindowsJobObject | None = None

    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        if sys.platform == "win32":
            try:
                job = WindowsJobObject()
                job.assign_process(proc.pid)
            except Exception:
                pass

        stdin_payload = json.dumps(input_data, ensure_ascii=False)
        out_str, err_str = proc.communicate(input=stdin_payload, timeout=float(timeout_seconds))
        if proc.returncode != 0:
            raise RuntimeError(f"CodeNode exited with code {proc.returncode}: {err_str.strip()[:600]}")

        trimmed = (out_str or "").strip()
        if not trimmed:
            return {"stdout": "", "ok": True}
        try:
            return json.loads(trimmed)
        except Exception:
            return {"stdout": trimmed[:32_000], "ok": True}
    finally:
        if job is not None:
            job.close()


class CodeNodeExecutor:
    """Sandboxed Python/Node script transformer node (like n8n Code node)."""

    def __init__(
        self,
        node_spec: CodeNode,
        *,
        workspace_dir: Path | None = None,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.workspace_dir = workspace_dir
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        try:
            output = await asyncio.to_thread(
                _run_sandboxed_script_sync,
                language=self.node_spec.language,
                script=self.node_spec.script,
                input_data=input_data,
                workspace_dir=self.workspace_dir,
                timeout_seconds=float(self.node_spec.timeout_seconds),
            )
        except subprocess.TimeoutExpired as exc:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.node_timeout,
                    message=f"CodeNode '{key.node_id}' timed out after {self.node_spec.timeout_seconds}s",
                )
            ) from exc
        except Exception as exc:
            raise NodeExecutionError(
                StructuredError.create(code=ErrorCode.tool_failed, message=str(exc))
            ) from exc

        validate_against_schema(output, self.node_spec.output_schema, self.schema_resolver, key.node_id)
        return output


class HumanGateNodeExecutor:
    """Explicit HITL pause/approval/input node that integrates with Studio HITL Gate."""

    def __init__(
        self,
        node_spec: HumanGateNode,
        *,
        storage: Storage,
        id_generator: IdGenerator,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.storage = storage
        self.id_generator = id_generator
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        call_id = f"call_humangate_{str(key.run_id)[:8]}_{key.node_id}_{key.iteration}"

        def _find_approval(conn: Any) -> dict[str, Any] | None:
            evs = events.events_after(conn, key.run_id, after_seq=0, limit=100_000)
            for ev in reversed(evs):
                if (
                    ev.node_id == key.node_id
                    and ev.iteration == key.iteration
                    and ev.type == EventType.approval_approved
                ):
                    if ev.payload_id is not None:
                        rec = payloads.get_payload(conn, ev.payload_id)
                        if rec is not None and isinstance(rec.content, Mapping):
                            return dict(rec.content)
                    if isinstance(ev.data, Mapping):
                        return dict(ev.data)
                    return {"approved": True}
            return None

        approval = await self.storage.read(_find_approval)
        if approval is not None:
            result = {
                "approved": True,
                "feedback": str(approval.get("feedback") or approval.get("comment") or ""),
                "modified_args": approval.get("modified_args"),
                "input": input_data,
            }
            validate_against_schema(result, self.node_spec.output_schema, self.schema_resolver, key.node_id)
            return result

        rendered_prompt = str(render_template_value(self.node_spec.prompt, input_data))
        now = self.storage.clock.now()
        cp_payload_id = self.id_generator.payload_id()
        args_obj = {
            "question": rendered_prompt,
            "require_feedback": self.node_spec.require_feedback,
            "input_preview": redact_json_data(input_data),
        }

        def _write_gate_request(tx: Any) -> None:
            payloads.insert_payload(
                tx.conn,
                PayloadRecord(
                    payload_id=cp_payload_id,
                    run_id=key.run_id,
                    kind=PayloadKind.tool_args,
                    content=redact_json_data({"type": "human_gate", "arguments": args_obj}),
                    created_at=now,
                    expires_at=now + timedelta(days=30),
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
                    data={
                        "call_id": call_id,
                        "tool": "runtime",
                        "operation": "human_gate",
                        "effect": ToolEffect.destructive.value,
                        "arguments": {"question": rendered_prompt[:1500]},
                    },
                ),
                now,
            )

        await self.storage.write(_write_gate_request)
        raise ApprovalRequiredError(
            call_id=call_id,
            tool="runtime",
            operation="human_gate",
            effect=ToolEffect.destructive,
            arguments={"question": rendered_prompt},
            checkpoint_payload_id=cp_payload_id,
        )


class ForEachNodeExecutor:
    """Dynamic fan-out loop node iterating over an upstream list with bounded concurrency."""

    def __init__(
        self,
        node_spec: ForEachNode,
        *,
        secret_store: SecretStore | None = None,
        mcp_manager: McpSessionManager | None = None,
        workspace_dir: Path | None = None,
        schema_resolver: SchemaResolver | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.secret_store = secret_store
        self.mcp_manager = mcp_manager
        self.workspace_dir = workspace_dir
        self.schema_resolver = schema_resolver

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        raw_items = (
            input_data
            if isinstance(input_data, list)
            else _resolve_dotted_path(input_data, self.node_spec.items_field)
        )
        if not isinstance(raw_items, list):
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.output_schema_violation,
                    message=f"ForEachNode '{key.node_id}' expected a list at '{self.node_spec.items_field}', got {type(raw_items).__name__}.",
                )
            )

        sem = asyncio.Semaphore(int(self.node_spec.max_concurrency))

        async def _process_one(idx: int, item: Any) -> Any:
            item_ctx = {"item": item, "index": idx, "input": input_data}
            async with sem:
                if self.node_spec.mode == "code":
                    return await asyncio.to_thread(
                        _run_sandboxed_script_sync,
                        language=self.node_spec.language,
                        script=self.node_spec.script or "result = input_data['item']",
                        input_data=item_ctx,
                        workspace_dir=self.workspace_dir,
                        timeout_seconds=float(self.node_spec.timeout_seconds),
                    )
                if self.node_spec.mode == "http":
                    sub_http = HttpNode(
                        id=key.node_id,
                        type="http",
                        method=self.node_spec.method,
                        url=self.node_spec.url,
                        headers=self.node_spec.headers,
                        body=item,
                        timeout_seconds=self.node_spec.timeout_seconds,
                    )
                    return await HttpNodeExecutor(sub_http, secret_store=self.secret_store).execute(key, attempt, item_ctx)
                if self.node_spec.mode == "mcp_call":
                    if self.node_spec.tool is None or not self.node_spec.operation:
                        raise NodeExecutionError(
                            StructuredError.create(
                                code=ErrorCode.internal_error,
                                message=f"ForEachNode '{key.node_id}' in mcp_call mode requires 'tool' and 'operation'.",
                            )
                        )
                    sub_mcp = McpCallNode(
                        id=key.node_id,
                        type="mcp_call",
                        tool=self.node_spec.tool,
                        operation=self.node_spec.operation,
                        arguments=self.node_spec.arguments,
                        timeout_seconds=self.node_spec.timeout_seconds,
                    )
                    return await McpCallNodeExecutor(
                        sub_mcp,
                        mcp_manager=self.mcp_manager,
                        workspace_dir=self.workspace_dir,
                    ).execute(key, attempt, item_ctx)
                return item

        results = list(await asyncio.gather(*(_process_one(i, it) for i, it in enumerate(raw_items))))
        output = {"count": len(results), "results": results}
        validate_against_schema(output, self.node_spec.output_schema, self.schema_resolver, key.node_id)
        return output
