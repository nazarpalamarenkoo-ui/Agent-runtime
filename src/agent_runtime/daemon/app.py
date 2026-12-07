import asyncio
from collections.abc import AsyncIterator
import json
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agent_runtime.common.ids import PayloadId, RunId
from agent_runtime.common.project_state import (
    create_git_checkpoint,
    get_workspace_git_status_and_diff,
    load_or_detect_project_manifest,
    resolve_runtime_repo_root,
    rollback_workspace_to_ref,
    save_project_manifest,
)
from agent_runtime.common.upgrade_skills import (
    build_upgrade_pipeline_spec,
    list_upgrade_packs_dicts,
)
from agent_runtime.contracts.base import SpecId, StrictModel
from agent_runtime.contracts.events import Event
from agent_runtime.contracts.states import RunStatus
from agent_runtime.engine.engine import (
    EngineError,
    MaxActiveRunsExceeded,
    PipelineValidationError,
    SchemaResolverRequiredError,
    StateConflictError,
)
from agent_runtime.engine.preflight import PreflightError
from agent_runtime.security.contracts import SecurityViolation
from agent_runtime.storage.errors import NotFound
from agent_runtime.storage.repositories import payloads as payloads_repo
from agent_runtime.validation.loader import load_pipeline_data
from agent_runtime.validation.schema_resolver import (
    FileSchemaResolver,
    SchemaResolver,
    SnapshotSchemaResolver,
)
from agent_runtime.engine.pipeline_generator import generate_pipeline_from_prompt
from agent_runtime.models.registry import DEFAULT_MODEL_REGISTRY
if TYPE_CHECKING:
    from agent_runtime.daemon.lifecycle import DaemonServer

logger = logging.getLogger("agent_runtime.daemon.access")

DEFAULT_MAX_BODY_BYTES: int = 4 * 1024 * 1024  # 4 MB
DEFAULT_SSE_HEARTBEAT_SECONDS: float = 15.0

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "localhost",
    "[::1]",
    "::1",
})

FORBIDDEN_URL_TOKEN_KEYS: frozenset[str] = frozenset({
    "token",
    "access_token",
    "auth_token",
    "api_key",
    "apikey",
    "bearer",
    "authorization",
})


def error_response(
    code: str,
    message: str,
    status_code: int,
    *,
    current_status: str | None = None,
) -> JSONResponse:
    err_obj: dict[str, Any] = {"code": code, "message": message}
    if current_status is not None:
        err_obj["current_status"] = current_status
    return JSONResponse({"error": err_obj}, status_code=status_code)


def _is_valid_loopback_host(host_header: str) -> bool:
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if raw.startswith("["):
        # IPv6 e.g. [::1]:54321 or [::1]
        if "]" not in raw:
            return False
        host_part = raw[: raw.index("]") + 1]
        return host_part in ALLOWED_LOOPBACK_HOSTS
    host_part = raw.split(":", 1)[0]
    return host_part in ALLOWED_LOOPBACK_HOSTS


def _serialize_event_metadata(ev: Event) -> dict[str, Any]:
    """Returns event metadata only (without heavy prompt/response bodies)."""
    if isinstance(ev.data, StrictModel):
        data_val: Any = ev.data.model_dump(mode="json")
    else:
        data_val = ev.data

    return {
        "seq": ev.seq,
        "ts": ev.ts.isoformat(),
        "type": ev.type.value,
        "run_id": str(ev.run_id),
        "node_id": ev.node_id,
        "iteration": ev.iteration,
        "attempt": ev.attempt,
        "error_code": ev.error_code.value if ev.error_code else None,
        "payload_id": str(ev.payload_id) if ev.payload_id else None,
        "data": data_val,
    }


class ControlSecurityMiddleware(BaseHTTPMiddleware):
    """Control API security middleware enforcing loopback Host, no Origin, Bearer auth, and body limits."""

    def __init__(
        self,
        app: Any,
        server: "DaemonServer",
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        super().__init__(app)
        self.server = server
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        t0 = time.perf_counter()
        response: Response
        try:
            response = await self._check_and_handle(request, call_next)
        except Exception as exc:
            logger.error("Unhandled error in Control API: %s", exc, exc_info=exc)
            response = error_response("internal_error", "Internal server error", 500)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("%s %s -> %d (%.1fms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    async def _check_and_handle(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # 1. Host header check (DNS rebinding protection)
        host_header = request.headers.get("host", "")
        if not _is_valid_loopback_host(host_header):
            return error_response(
                "forbidden_host",
                f"Forbidden Host header '{host_header}'. Control API only accepts loopback requests.",
                403,
            )

        # 2. Reject any Origin header (browser CSRF/SSRF protection)
        if "origin" in request.headers:
            return error_response(
                "forbidden_origin",
                "Origin header is strictly forbidden on Control API.",
                403,
            )

        # 3. Disallow tokens in URL query parameters
        for k, v in request.query_params.multi_items():
            if k.lower() in FORBIDDEN_URL_TOKEN_KEYS or v.startswith("art_"):
                return error_response(
                    "token_in_url_forbidden",
                    "Authentication tokens must never be passed in URL query parameters.",
                    403,
                )

        # 4. Verify Authorization: Bearer <token>
        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer ") and not auth_header.startswith("bearer "):
            return error_response(
                "unauthorized",
                "Missing or invalid Authorization header; expected 'Bearer <token>'.",
                401,
            )

        raw_token = auth_header[7:].strip()
        if self.server.token_manager is None:
            return error_response("internal_error", "Token manager is not initialized", 500)

        client_name = self.server.token_manager.verify_token(raw_token)
        if client_name is None:
            return error_response(
                "unauthorized",
                "Invalid or revoked Bearer token.",
                401,
            )
        request.state.client_name = client_name

        # 5. Require application/json and body size limit for POST/PUT/PATCH
        if request.method in ("POST", "PUT", "PATCH"):
            content_type = request.headers.get("content-type", "").lower()
            if not content_type.startswith("application/json"):
                return error_response(
                    "invalid_content_type",
                    "POST requests must specify 'Content-Type: application/json'.",
                    415,
                )

            content_length_str = request.headers.get("content-length")
            if content_length_str is not None:
                try:
                    if int(content_length_str) > self.max_body_bytes:
                        return error_response(
                            "payload_too_large",
                            f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes.",
                            413,
                        )
                except ValueError:
                    return error_response("bad_request", "Invalid Content-Length header", 400)

            body_bytes = await request.body()
            if len(body_bytes) > self.max_body_bytes:
                return error_response(
                    "payload_too_large",
                    f"Request body ({len(body_bytes)} bytes) exceeds limit of {self.max_body_bytes} bytes.",
                    413,
                )

        return await call_next(request)


async def _parse_json_body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw or not raw.strip():
        return {}
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON request body must be an object")
    return data


def create_control_app(
    server: "DaemonServer",
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    sse_heartbeat_seconds: float = DEFAULT_SSE_HEARTBEAT_SECONDS,
) -> Starlette:
    async def handle_handshake(request: Request) -> Response:
        info = server.control_info
        return JSONResponse({
            "protocol_version": 1,
            "version": info.version if info else "0.1.0",
            "pid": info.pid if info else None,
            "started_at": info.started_at.isoformat() if info else None,
            "client": getattr(request.state, "client_name", "unknown"),
        })

    async def handle_status(request: Request) -> Response:
        eng = server.engine
        info = server.control_info
        active_count = len(eng._active_runs) if eng else 0
        max_runs = eng.config.max_active_runs if eng else 0
        is_stopping = server.is_shutting_down
        return JSONResponse({
            "status": "shutting_down" if is_stopping else "running",
            "pid": info.pid if info else None,
            "host": info.host if info else "127.0.0.1",
            "port": info.port if info else None,
            "started_at": info.started_at.isoformat() if info else None,
            "runtime_home": str(server.runtime_home),
            "active_runs_count": active_count,
            "max_active_runs": max_runs,
        })

    async def handle_start_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        if "schema_dir" in body:
            return error_response(
                "bad_request",
                "Parameter 'schema_dir' is forbidden on Control API; pass 'schemas' snapshot dictionary instead.",
                400,
            )

        raw_spec = body.get("spec")
        if not isinstance(raw_spec, dict):
            return error_response("bad_request", "Field 'spec' (JSON object) is required", 400)

        run_input = body.get("input", {})
        workspace = body.get("workspace")
        run_id_raw = body.get("run_id")
        pinned = bool(body.get("pinned", False))
        inline_schemas = body.get("schemas")

        req_resolver: SchemaResolver | None = eng.schema_resolver
        if isinstance(inline_schemas, dict) and inline_schemas:
            try:
                req_resolver = SnapshotSchemaResolver(inline_schemas, fallback=eng.schema_resolver)
            except Exception as exc:
                return error_response("validation_error", f"Invalid inline schemas: {exc}", 422)

        load_res = load_pipeline_data(raw_spec, resolver=req_resolver)
        if not load_res.ok or load_res.spec is None:
            msgs = "; ".join(i.message for i in load_res.report.errors)
            return error_response("validation_error", f"Pipeline validation failed: {msgs}", 422)

        try:
            created = await eng.start_run(
                load_res.spec,
                run_input,
                run_id=RunId(run_id_raw) if isinstance(run_id_raw, str) and run_id_raw else None,
                workspace=workspace,
                schemas=inline_schemas if isinstance(inline_schemas, dict) else None,
                pinned=pinned,
                wait=False,
            )
            return JSONResponse(created.model_dump(mode="json"), status_code=202)
        except MaxActiveRunsExceeded as exc:
            return error_response("max_active_runs_exceeded", str(exc), 429)
        except StateConflictError as exc:
            return error_response("state_conflict", str(exc), 409, current_status=exc.current_status)
        except (PipelineValidationError, PreflightError, SchemaResolverRequiredError, SecurityViolation) as exc:
            return error_response("validation_error", str(exc), 422)
        except EngineError as exc:
            return error_response("engine_error", str(exc), 400)

    async def handle_list_runs(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        status_param = request.query_params.get("status")
        limit_param = request.query_params.get("limit", "100")
        try:
            limit = max(1, min(1000, int(limit_param)))
        except ValueError:
            return error_response("bad_request", "Invalid 'limit' parameter", 400)

        statuses: list[RunStatus] | None = None
        if status_param:
            try:
                statuses = [RunStatus(s.strip()) for s in status_param.split(",") if s.strip()]
            except ValueError as exc:
                return error_response("bad_request", f"Invalid status filter: {exc}", 400)

        runs_list = await eng.list_runs(statuses=statuses, limit=limit)
        return JSONResponse({"runs": [r.model_dump(mode="json") for r in runs_list]})

    async def handle_get_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            detail = await eng.get_run_detail(run_id)
            output = None
            if detail.run.status == RunStatus.succeeded:
                output = await eng.get_run_output(run_id)
            data = detail.model_dump(mode="json")
            data["output"] = output
            return JSONResponse(data)
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)

    async def handle_cancel_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            await eng.cancel_run(run_id, strict_conflict=True)
            detail = await eng.get_run_detail(run_id)
            return JSONResponse(detail.model_dump(mode="json"))
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)
        except StateConflictError as exc:
            return error_response("state_conflict", str(exc), 409, current_status=exc.current_status)
        
    async def handle_retry_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)
        run_id = RunId(request.path_params["run_id"])
        try:
            detail = await eng.retry_failed_run(run_id)
            return JSONResponse(detail.model_dump(mode="json"))
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)
        
    async def handle_resume_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            detail_before = await eng.get_run_detail(run_id)
            if detail_before.run.status in (RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled):
                return error_response(
                    "state_conflict",
                    f"Cannot resume run '{run_id}' in terminal status '{detail_before.run.status.value}'",
                    409,
                    current_status=detail_before.run.status.value,
                )
            resumed = await eng.resume_run(run_id, wait=False)
            return JSONResponse(resumed.model_dump(mode="json"))
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)
        except MaxActiveRunsExceeded as exc:
            return error_response("max_active_runs_exceeded", str(exc), 429)
        except StateConflictError as exc:
            return error_response("state_conflict", str(exc), 409, current_status=exc.current_status)

    async def handle_resolve_node(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        node_id = request.path_params["node_id"]
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        raw_action = str(body.get("action") or "").strip().lower()
        action_aliases = {
            "retry": "retry",
            "skip": "skip",
            "mark_failed": "skip",
            "completed": "completed",
            "mark_succeeded": "completed",
        }
        action = action_aliases.get(raw_action)
        if action not in ("retry", "skip", "completed"):
            return error_response(
                "bad_request",
                f"Invalid action '{raw_action}'; must be 'retry', 'skip', or 'completed'",
                400,
            )

        comment = body.get("comment")
        output = body.get("output")
        iteration = int(body.get("iteration", 1))

        try:
            detail = await eng.resolve_node(
                run_id,
                node_id,  # type: ignore[arg-type]
                action,
                comment=str(comment) if comment is not None else None,
                output=output,
                iteration=iteration,
                wait=False,
            )
            return JSONResponse(detail.model_dump(mode="json"))
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)
        except StateConflictError as exc:
            return error_response("state_conflict", str(exc), 409, current_status=exc.current_status)
        except ValueError as exc:
            return error_response("bad_request", str(exc), 400)

    def _parse_after_seq(request: Request) -> int:
        last_event_id = request.headers.get("last-event-id")
        if last_event_id is not None and last_event_id.strip():
            return max(0, int(last_event_id.strip()))
        after_param = request.query_params.get("after", "0")
        return max(0, int(after_param))

    async def _sse_event_generator(
        request: Request,
        run_id: RunId | None,
        initial_after: int,
    ) -> AsyncIterator[str]:
        from agent_runtime.llm.live_stream import get_active_streams_for_run

        eng = server.engine
        assert eng is not None
        cursor_seq = initial_after
        last_heartbeat = time.monotonic()
        last_stream_sig = ""

        while not server.is_shutting_down:
            if await request.is_disconnected():
                break

            batch = await eng.events_after(run_id, after=cursor_seq, limit=100)
            if batch:
                for ev in batch:
                    cursor_seq = ev.seq
                    meta = _serialize_event_metadata(ev)
                    payload = json.dumps(meta, separators=(",", ":"), ensure_ascii=False)
                    yield f"id: {ev.seq}\nevent: {ev.type.value}\ndata: {payload}\n\n"
                last_heartbeat = time.monotonic()
                continue

            # Live LLM generation streaming (without writing intermediate bytes to SQLite)
            active_streams = get_active_streams_for_run(str(run_id) if run_id else None)
            if active_streams:
                cur_sig = json.dumps(active_streams, sort_keys=True, ensure_ascii=False)
                if cur_sig != last_stream_sig:
                    last_stream_sig = cur_sig
                    delta_payload = json.dumps(
                        {
                            "seq": -1,
                            "ts": server.clock.now().isoformat(),
                            "type": "llm.delta",
                            "run_id": str(run_id or active_streams[0]["run_id"]),
                            "node_id": active_streams[0]["node_id"],
                            "iteration": active_streams[0]["iteration"],
                            "attempt": 1,
                            "error_code": None,
                            "payload_id": None,
                            "data": {"streams": active_streams},
                        },
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    yield f"event: llm.delta\ndata: {delta_payload}\n\n"

            now_mono = time.monotonic()
            if now_mono - last_heartbeat >= sse_heartbeat_seconds:
                yield ": heartbeat\n\n"
                last_heartbeat = now_mono

            try:
                await asyncio.wait_for(server._shutdown_event.wait(), timeout=0.15)
                break
            except TimeoutError:
                pass

    async def handle_run_events(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            await eng.get_run_detail(run_id)
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)

        try:
            after_seq = _parse_after_seq(request)
        except ValueError:
            return error_response("bad_request", "Invalid 'after' or 'Last-Event-ID' integer", 400)

        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept.lower() or request.query_params.get("stream") == "1":
            return StreamingResponse(
                _sse_event_generator(request, run_id, after_seq),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        limit_str = request.query_params.get("limit", "100")
        try:
            limit = max(1, min(1000, int(limit_str)))
        except ValueError:
            return error_response("bad_request", "Invalid 'limit' parameter", 400)

        evs = await eng.events_after(run_id, after=after_seq, limit=limit)
        return JSONResponse({"events": [_serialize_event_metadata(e) for e in evs]})

    async def handle_run_events_stream(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            await eng.get_run_detail(run_id)
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)

        try:
            after_seq = _parse_after_seq(request)
        except ValueError:
            return error_response("bad_request", "Invalid 'after' or 'Last-Event-ID' integer", 400)

        return StreamingResponse(
            _sse_event_generator(request, run_id, after_seq),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def handle_global_events(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        try:
            after_seq = _parse_after_seq(request)
        except ValueError:
            return error_response("bad_request", "Invalid 'after' or 'Last-Event-ID' integer", 400)

        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept.lower() or request.query_params.get("stream") == "1":
            return StreamingResponse(
                _sse_event_generator(request, None, after_seq),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        limit_str = request.query_params.get("limit", "100")
        try:
            limit = max(1, min(1000, int(limit_str)))
        except ValueError:
            return error_response("bad_request", "Invalid 'limit' parameter", 400)

        evs = await eng.events_after(None, after=after_seq, limit=limit)
        return JSONResponse({"events": [_serialize_event_metadata(e) for e in evs]})

    async def handle_global_events_stream(request: Request) -> Response:
        try:
            after_seq = _parse_after_seq(request)
        except ValueError:
            return error_response("bad_request", "Invalid 'after' or 'Last-Event-ID' integer", 400)

        return StreamingResponse(
            _sse_event_generator(request, None, after_seq),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def handle_get_payload(request: Request) -> Response:
        if server.storage is None:
            return error_response("internal_error", "Storage not initialized", 500)

        payload_id = PayloadId(request.path_params["payload_id"])
        record = await server.storage.read(lambda conn: payloads_repo.get_payload(conn, payload_id))
        if record is None:
            return error_response("not_found", f"Payload '{payload_id}' not found", 404)

        now = server.clock.now()
        if record.expires_at is not None and record.expires_at <= now:
            return error_response(
                "payload_expired",
                f"Payload '{payload_id}' has expired at {record.expires_at.isoformat()}",
                410,
            )

        return JSONResponse(record.model_dump(mode="json"))

    async def handle_mcp_reload(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        if "path" in body:
            return error_response(
                "policy_denied",
                "Passing custom 'path' to /v1/mcp/reload is forbidden (B3). Recipes are loaded strictly from runtime_home.",
                400,
            )

        try:
            reloaded = await eng.reload_mcp_recipes()
            await eng.reload_secrets()
            return JSONResponse({"recipes": sorted(reloaded.keys())})
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)

    async def handle_shutdown(request: Request) -> Response:
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        drain_timeout = float(body.get("drain_timeout", 2.0))
        force_timeout = float(body.get("force_timeout", 5.0))
        server.request_shutdown(drain_timeout=drain_timeout, force_timeout=force_timeout)
        return JSONResponse({"status": "shutting_down", "drain_timeout": drain_timeout})
    
    async def handle_secrets_reload(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        cred_ref = body.get("credentials_ref")
        invalidated = await eng.reload_secrets(
            str(cred_ref) if isinstance(cred_ref, str) and cred_ref else None
        )
        return JSONResponse({"invalidated_adapters": invalidated})
    
    async def handle_list_clients(request: Request) -> Response:
        if server.token_manager is None:
            return error_response("internal_error", "Token manager not initialized", 500)
        clients = await server.token_manager.list_clients()
        return JSONResponse({"clients": [c.model_dump(mode="json") for c in clients]})

    async def handle_add_client(request: Request) -> Response:
        if server.token_manager is None:
            return error_response("internal_error", "Token manager not initialized", 500)

        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        client_name = str(body.get("client_name", "")).strip()
        overwrite = bool(body.get("overwrite", False))
        try:
            rec, _ = await server.token_manager.create_client(client_name, overwrite=overwrite)
            token_path = server.token_manager.token_file_path(client_name)
            return JSONResponse(
                {
                    "client": rec.model_dump(mode="json"),
                    "token_file": str(token_path),
                },
                status_code=201,
            )
        except ValueError as exc:
            return error_response("bad_request", str(exc), 400)
        
    async def handle_approve_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        node_id = body.get("node_id")
        comment = body.get("comment")
        feedback = body.get("feedback")
        modified_args = body.get("modified_args")
        if modified_args is not None and not isinstance(modified_args, dict):
            return error_response("bad_request", "'modified_args' must be a JSON object", 400)
        iteration = int(body.get("iteration", 1))

        try:
            detail = await eng.approve_run(
                run_id,
                node_id=SpecId(str(node_id)) if node_id else None,
                comment=str(comment) if comment is not None else None,
                feedback=str(feedback) if feedback is not None else None,
                modified_args=modified_args,
                iteration=iteration,
                wait=False,
            )
            return JSONResponse(detail.model_dump(mode="json"))
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)
        except StateConflictError as exc:
            return error_response("state_conflict", str(exc), 409, current_status=exc.current_status)

    async def handle_reject_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)

        run_id = RunId(request.path_params["run_id"])
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        node_id = body.get("node_id")
        comment = body.get("comment")
        iteration = int(body.get("iteration", 1))

        try:
            detail = await eng.reject_run(
                run_id,
                node_id=SpecId(str(node_id)) if node_id else None,
                comment=str(comment) if comment is not None else None,
                iteration=iteration,
            )
            return JSONResponse(detail.model_dump(mode="json"))
        except NotFound as exc:
            return error_response("not_found", str(exc), 404)
        except StateConflictError as exc:
            return error_response("state_conflict", str(exc), 409, current_status=exc.current_status)
        
    async def handle_revoke_client(request: Request) -> Response:
        if server.token_manager is None:
            return error_response("internal_error", "Token manager not initialized", 500)

        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        client_name = request.path_params["client_name"]
        caller_client = getattr(request.state, "client_name", None)
        force = bool(body.get("force", False))

        if client_name == caller_client:
            return error_response(
                "self_revoke_forbidden",
                f"Cannot revoke currently authenticated client '{client_name}'. Use another client profile.",
                400,
            )

        if client_name == "default" and not force:
            return error_response(
                "force_required",
                "Revoking 'default' client token requires force=true.",
                400,
            )

        revoked = await server.token_manager.revoke_client(client_name)
        if not revoked:
            return error_response("not_found", f"Active client '{client_name}' not found", 404)
        return JSONResponse({"client_name": client_name, "revoked": True})
    
    async def handle_generate_pipeline(request: Request) -> Response:
        try:
            eng = server.engine
            if eng is None:
                return error_response("internal_error", "Engine not initialized", 500)

            body = await _parse_json_body(request)
            task_prompt = str(body.get("prompt") or "").strip()
            if not task_prompt:
                return error_response("bad_request", "Field 'prompt' is required", 400)

            workspace_raw = str(body.get("workspace") or "").strip()
            ws_path = Path(workspace_raw).resolve() if workspace_raw else None

            db_skills = await eng.list_skills(workspace=str(ws_path) if ws_path else None, limit=50)
            skill_slugs = [str(s.slug) for s in db_skills]

            available_tools_map: dict[str, list[str]] = {}
            if server.mcp_manager:
                for slug, res_rec in server.mcp_manager.recipes.items():
                    available_tools_map[slug] = list(res_rec.recipe.operations.keys())
            if not available_tools_map:
                available_tools_map["fs"] = [
                    "list_dir", "read", "read_outline", "read_range",
                    "grep", "write_file", "patch", "edit_lines",
                    "delete_file", "move_file", "run_check",
                ]

            model_presets = body.get("model_presets") if isinstance(body.get("model_presets"), list) else []
            default_cred = str(body.get("credentials_ref") or "live_key").strip()
            selected_provider = str(body.get("selected_provider") or "").strip()
            selected_model = str(body.get("selected_model") or "").strip()

            generated = await generate_pipeline_from_prompt(
                prompt=task_prompt,
                adapter_factory=eng.adapter_factory,
                secret_store=server.secret_store,
                runtime_home=server.runtime_home,
                available_tools=available_tools_map,
                model_presets=model_presets,
                default_credentials_ref=default_cred,
                selected_provider=selected_provider,
                selected_model=selected_model,
                workspace_dir=ws_path,
                available_skills=skill_slugs,
            )
            return JSONResponse({"ok": True, "spec": generated})
        except Exception as exc:
            logger.error("Failed generating pipeline from prompt: %s", exc, exc_info=exc)
            return error_response("generation_failed", f"{type(exc).__name__}: {exc}", 500)

    def _resolve_upgrade_target(target_mode: str, workspace_raw: str) -> Path:
        if target_mode == "workspace" and workspace_raw.strip():
            return Path(workspace_raw.strip()).resolve()
        return resolve_runtime_repo_root()

    async def handle_self_upgrade_info(request: Request) -> Response:
        target_mode = (request.query_params.get("target") or "runtime").strip().lower()
        ws_raw = request.query_params.get("workspace", "").strip()
        target_dir = _resolve_upgrade_target(target_mode, ws_raw)
        manifest = await asyncio.to_thread(load_or_detect_project_manifest, target_dir)
        git_info = await asyncio.to_thread(get_workspace_git_status_and_diff, target_dir)
        return JSONResponse({
            "target_mode": "workspace" if (target_mode == "workspace" and ws_raw) else "runtime",
            "repo_root": str(resolve_runtime_repo_root()),
            "target_dir": str(target_dir),
            "manifest": manifest.model_dump(mode="json"),
            "git": git_info,
            "upgrade_packs": list_upgrade_packs_dicts(is_runtime=manifest.is_runtime_repo),
        })

    async def handle_self_upgrade_checkpoint(request: Request) -> Response:
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        target_mode = str(body.get("target") or "runtime").strip().lower()
        ws_raw = str(body.get("workspace") or "").strip()
        target_dir = _resolve_upgrade_target(target_mode, ws_raw)
        message = str(body.get("message") or "Manual checkpoint from Studio").strip()
        manifest = await asyncio.to_thread(load_or_detect_project_manifest, target_dir)
        await asyncio.to_thread(save_project_manifest, target_dir, manifest)
        res = await asyncio.to_thread(create_git_checkpoint, target_dir, message)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    async def handle_self_upgrade_rollback(request: Request) -> Response:
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        target_mode = str(body.get("target") or "runtime").strip().lower()
        ws_raw = str(body.get("workspace") or "").strip()
        target_dir = _resolve_upgrade_target(target_mode, ws_raw)
        target_ref = str(body.get("ref") or "HEAD").strip()
        res = await asyncio.to_thread(rollback_workspace_to_ref, target_dir, target_ref)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    async def handle_self_upgrade_run(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)
        try:
            body = await _parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        target_mode = str(body.get("target") or "runtime").strip().lower()
        ws_raw = str(body.get("workspace") or "").strip()
        target_dir = _resolve_upgrade_target(target_mode, ws_raw)

        prompt_text = str(body.get("prompt") or "").strip()
        pack_id = str(body.get("upgrade_pack_id") or "").strip() or None
        if not prompt_text and not pack_id:
            return error_response("bad_request", "Either 'prompt' or 'upgrade_pack_id' is required", 400)

        provider = str(body.get("provider") or "gemini").strip().lower()
        model = str(body.get("model") or "gemini-3.8-flash").strip()
        cred_ref = str(body.get("credentials_ref") or "").strip()
        if not cred_ref and server.runtime_home is not None:
            idx_p = server.runtime_home / "secrets_index.json"
            if idx_p.is_file():
                try:
                    idx_d = json.loads(idx_p.read_text(encoding="utf-8"))
                    for k, hosts in idx_d.items():
                        if provider in k.lower() or any(provider in str(h).lower() for h in hosts):
                            cred_ref = str(k)
                            break
                    if not cred_ref and idx_d:
                        cred_ref = str(next(iter(idx_d.keys())))
                except Exception:
                    pass
        if not cred_ref:
            cred_ref = "live_key"

        manifest = await asyncio.to_thread(load_or_detect_project_manifest, target_dir)
        await asyncio.to_thread(save_project_manifest, target_dir, manifest)

        checkpoint_res: dict[str, Any] = {}
        if bool(body.get("auto_checkpoint", True)):
            cp_msg = f"pre-upgrade: {pack_id or prompt_text[:50]}"
            checkpoint_res = await asyncio.to_thread(create_git_checkpoint, target_dir, cp_msg)

        fs_ops: list[str] = [
            "list_dir", "read", "read_outline", "read_range",
            "grep", "write_file", "patch", "edit_lines",
            "delete_file", "move_file", "run_check",
        ]
        if server.mcp_manager and "fs" in server.mcp_manager.recipes:
            fs_ops = list(server.mcp_manager.recipes["fs"].recipe.operations.keys())

        raw_spec, inline_schemas = build_upgrade_pipeline_spec(
            prompt=prompt_text,
            manifest=manifest,
            provider=provider,
            model=model,
            credentials_ref=cred_ref,
            upgrade_pack_id=pack_id,
            fs_operations=fs_ops,
        )

        req_resolver = SnapshotSchemaResolver(inline_schemas, fallback=eng.schema_resolver)
        load_res = load_pipeline_data(raw_spec, resolver=req_resolver)
        if not load_res.ok or load_res.spec is None:
            msgs = "; ".join(i.message for i in load_res.report.errors)
            return error_response("validation_error", f"Self-upgrade pipeline validation failed: {msgs}", 422)

        try:
            created = await eng.start_run(
                load_res.spec,
                {"upgrade_prompt": prompt_text, "upgrade_pack_id": pack_id, "target_mode": target_mode},
                workspace=target_dir,
                schemas=inline_schemas,
                wait=False,
            )
            payload = created.model_dump(mode="json")
            payload["checkpoint"] = checkpoint_res
            payload["target_dir"] = str(target_dir)
            return JSONResponse(payload, status_code=202)
        except MaxActiveRunsExceeded as exc:
            return error_response("max_active_runs_exceeded", str(exc), 429)
        except (PipelineValidationError, PreflightError, SchemaResolverRequiredError, SecurityViolation) as exc:
            return error_response("validation_error", str(exc), 422)
        except EngineError as exc:
            return error_response("engine_error", str(exc), 400)

    async def handle_list_model_drivers(request: Request) -> Response:
        return JSONResponse({"drivers": DEFAULT_MODEL_REGISTRY.list_drivers()})

    from agent_runtime.daemon.routes import (
        build_memory_skills_routes,
        build_projects_and_chats_routes,
    )
    from agent_runtime.daemon.routes.task_hooks import build_task_hook_routes

    routes = [
        Route("/v1/handshake", handle_handshake, methods=["GET"]),
        Route("/v1/status", handle_status, methods=["GET"]),
        Route("/v1/runs", handle_start_run, methods=["POST"]),
        Route("/v1/runs", handle_list_runs, methods=["GET"]),
        Route("/v1/runs/{run_id}", handle_get_run, methods=["GET"]),
        Route("/v1/runs/{run_id}/cancel", handle_cancel_run, methods=["POST"]),
        Route("/v1/runs/{run_id}/resume", handle_resume_run, methods=["POST"]),
        Route("/v1/runs/{run_id}/nodes/{node_id}/resolve", handle_resolve_node, methods=["POST"]),
        Route("/v1/runs/{run_id}/events", handle_run_events, methods=["GET"]),
        Route("/v1/runs/{run_id}/stream", handle_run_events_stream, methods=["GET"]),
        Route("/v1/events", handle_global_events, methods=["GET"]),
        Route("/v1/events/stream", handle_global_events_stream, methods=["GET"]),
        Route("/v1/payloads/{payload_id}", handle_get_payload, methods=["GET"]),
        Route("/v1/mcp/reload", handle_mcp_reload, methods=["POST"]),
        Route("/v1/secrets/reload", handle_secrets_reload, methods=["POST"]),
        Route("/v1/runs/{run_id}/retry", handle_retry_run, methods=["POST"]),
        Route("/v1/runs/{run_id}/approve", handle_approve_run, methods=["POST"]),
        Route("/v1/runs/{run_id}/reject", handle_reject_run, methods=["POST"]),
        Route("/v1/shutdown", handle_shutdown, methods=["POST"]),
        Route("/v1/clients", handle_list_clients, methods=["GET"]),
        Route("/v1/clients", handle_add_client, methods=["POST"]),
        Route("/v1/pipelines/generate", handle_generate_pipeline, methods=["POST"]),
        Route("/v1/runtime/self-upgrade/info", handle_self_upgrade_info, methods=["GET"]),
        Route("/v1/runtime/self-upgrade/checkpoint", handle_self_upgrade_checkpoint, methods=["POST"]),
        Route("/v1/runtime/self-upgrade/rollback", handle_self_upgrade_rollback, methods=["POST"]),
        Route("/v1/runtime/self-upgrade/run", handle_self_upgrade_run, methods=["POST"]),
        Route("/v1/models/drivers", handle_list_model_drivers, methods=["GET"]),
        Route("/v1/clients/{client_name}/revoke", handle_revoke_client, methods=["POST"]),
        *build_memory_skills_routes(server, parse_json_body=_parse_json_body, error_response=error_response),
        *build_task_hook_routes(parse_json_body=_parse_json_body, error_response=error_response),
        *build_projects_and_chats_routes(server, parse_json_body=_parse_json_body, error_response=error_response),
    ]

    app = Starlette(routes=routes)
    app.add_middleware(
        ControlSecurityMiddleware,
        server=server,
        max_body_bytes=max_body_bytes,
    )
    return app
