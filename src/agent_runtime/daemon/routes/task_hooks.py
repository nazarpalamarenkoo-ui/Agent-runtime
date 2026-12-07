from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from agent_runtime.harness.hooks import create_task_hook, delete_task_hook, read_task_hook_state, review_task_hook_proposal

ParseJsonFn = Callable[[Request], Awaitable[dict[str, Any]]]
ErrorRespFn = Callable[..., JSONResponse]


def build_task_hook_routes(
    *,
    parse_json_body: ParseJsonFn,
    error_response: ErrorRespFn,
) -> list[Route]:
    async def handle_list_hooks(request: Request) -> Response:
        workspace = request.query_params.get("workspace", "").strip()
        if not workspace:
            return error_response("bad_request", "Query parameter 'workspace' is required", 400)
        try:
            state = await asyncio.to_thread(read_task_hook_state, workspace)
            return JSONResponse(state)
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)

    async def handle_review_hook(request: Request) -> Response:
        proposal_id = request.path_params["proposal_id"]
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        workspace = str(body.get("workspace") or "").strip()
        if not workspace:
            return error_response("bad_request", "Field 'workspace' is required", 400)
        action = str(body.get("action") or "").strip().lower()
        if action not in ("activate", "dismiss"):
            return error_response("bad_request", "Action must be 'activate' or 'dismiss'", 400)
        try:
            proposal = await asyncio.to_thread(
                review_task_hook_proposal,
                workspace,
                proposal_id,
                activate=action == "activate",
            )
            return JSONResponse({"proposal": proposal})
        except KeyError as exc:
            return error_response("not_found", str(exc), 404)
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)

    async def handle_create_hook(request: Request) -> Response:
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        workspace = str(body.get("workspace") or "").strip()
        if not workspace:
            return error_response("bad_request", "Field 'workspace' is required", 400)
        try:
            hook = await asyncio.to_thread(
                create_task_hook,
                workspace,
                title=str(body.get("title") or ""),
                instructions=str(body.get("instructions") or ""),
                match_all=body.get("match_all") if isinstance(body.get("match_all"), list) else [],
                match_any=body.get("match_any") if isinstance(body.get("match_any"), list) else [],
            )
            return JSONResponse({"hook": hook}, status_code=201)
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)

    async def handle_delete_hook(request: Request) -> Response:
        workspace = str(request.query_params.get("workspace") or "").strip()
        if not workspace:
            return error_response("bad_request", "Query parameter 'workspace' is required", 400)
        try:
            await asyncio.to_thread(delete_task_hook, workspace, request.path_params["hook_id"])
            return JSONResponse({"ok": True})
        except KeyError as exc:
            return error_response("not_found", str(exc), 404)
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)

    return [
        Route("/v1/task-hooks", handle_list_hooks, methods=["GET"]),
        Route("/v1/task-hooks", handle_create_hook, methods=["POST"]),
        Route("/v1/task-hooks/{hook_id}", handle_delete_hook, methods=["DELETE"]),
        Route("/v1/task-hooks/{proposal_id}/review", handle_review_hook, methods=["POST"]),
    ]
