from __future__ import annotations

from collections.abc import Awaitable, Callable
import logging
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from agent_runtime.engine.chat_runner import run_chat_turn
from agent_runtime.storage.repositories import projects as proj_repo

logger = logging.getLogger(__name__)

ParseJsonFn = Callable[[Request], Awaitable[dict[str, Any]]]
ErrorRespFn = Callable[..., JSONResponse]


def build_projects_and_chats_routes(
    server: Any,
    *,
    parse_json_body: ParseJsonFn,
    error_response: ErrorRespFn,
) -> list[Route]:
    async def handle_list_projects(request: Request) -> Response:
        items = await server.storage.read(proj_repo.list_projects)
        return JSONResponse({"projects": items})

    async def handle_create_project(request: Request) -> Response:
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        name = str(body.get("name") or "").strip()
        ws_path = str(body.get("workspace_path") or "").strip()
        if not name or not ws_path:
            return error_response("bad_request", "Fields 'name' and 'workspace_path' are required", 400)
        now_iso = server.storage.clock.now().isoformat()
        created = await server.storage.write(
            lambda tx: proj_repo.create_project(
                tx.conn,
                name=name,
                workspace_path=ws_path,
                description=str(body.get("description") or ""),
                now_iso=now_iso,
            )
        )
        init_nodes = body.get("initial_nodes")
        init_edges = body.get("initial_edges")
        if isinstance(init_nodes, list):
            await server.storage.write(
                lambda tx: proj_repo.create_workflow(
                    tx.conn,
                    project_id=created["project_id"],
                    name="Main Pipeline",
                    nodes=init_nodes,
                    edges=init_edges if isinstance(init_edges, list) else [],
                    now_iso=now_iso,
                )
            )
        return JSONResponse({"project": created}, status_code=201)

    async def handle_delete_project(request: Request) -> Response:
        pid = request.path_params["project_id"]
        deleted = await server.storage.write(lambda tx: proj_repo.delete_project(tx.conn, pid))
        if not deleted:
            return error_response("not_found", f"Project '{pid}' not found", 404)
        return JSONResponse({"ok": True, "project_id": pid})

    async def handle_list_workflows(request: Request) -> Response:
        pid = request.path_params["project_id"]
        items = await server.storage.read(lambda conn: proj_repo.list_workflows(conn, pid))
        return JSONResponse({"workflows": items})

    async def handle_create_workflow(request: Request) -> Response:
        pid = request.path_params["project_id"]
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        now_iso = server.storage.clock.now().isoformat()
        wf = await server.storage.write(
            lambda tx: proj_repo.create_workflow(
                tx.conn,
                project_id=pid,
                name=str(body.get("name") or "New Workflow"),
                task_prompt=str(body.get("task_prompt") or ""),
                nodes=body.get("nodes") if isinstance(body.get("nodes"), list) else [],
                edges=body.get("edges") if isinstance(body.get("edges"), list) else [],
                now_iso=now_iso,
            )
        )
        return JSONResponse({"workflow": wf}, status_code=201)

    async def handle_update_workflow(request: Request) -> Response:
        wid = request.path_params["workflow_id"]
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        now_iso = server.storage.clock.now().isoformat()
        updated = await server.storage.write(
            lambda tx: proj_repo.update_workflow(
                tx.conn,
                wid,
                name=body.get("name") if "name" in body else None,
                task_prompt=body.get("task_prompt") if "task_prompt" in body else None,
                nodes=body.get("nodes") if "nodes" in body else None,
                edges=body.get("edges") if "edges" in body else None,
                now_iso=now_iso,
            )
        )
        if updated is None:
            return error_response("not_found", f"Workflow '{wid}' not found", 404)
        return JSONResponse({"workflow": updated})

    async def handle_delete_workflow(request: Request) -> Response:
        wid = request.path_params["workflow_id"]
        deleted = await server.storage.write(lambda tx: proj_repo.delete_workflow(tx.conn, wid))
        if not deleted:
            return error_response("not_found", f"Workflow '{wid}' not found", 404)
        return JSONResponse({"ok": True, "workflow_id": wid})

    async def handle_list_chats(request: Request) -> Response:
        pid = request.path_params["project_id"]
        items = await server.storage.read(lambda conn: proj_repo.list_chat_threads(conn, pid))
        return JSONResponse({"threads": items})

    async def handle_create_chat(request: Request) -> Response:
        pid = request.path_params["project_id"]
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        now_iso = server.storage.clock.now().isoformat()
        th = await server.storage.write(
            lambda tx: proj_repo.create_chat_thread(
                tx.conn,
                project_id=pid,
                title=str(body.get("title") or "New Chat"),
                mode=str(body.get("mode") or "agent"),
                workflow_id=body.get("workflow_id"),
                provider=str(body.get("provider") or "groq"),
                model=str(body.get("model") or "qwen/qwen3.8-27b"),
                credentials_ref=body.get("credentials_ref"),
                tools=body.get("tools") if isinstance(body.get("tools"), list) else ["fs", "shell"],
                approval_mode=str(body.get("approval_mode") or "autonomous"),
                system_prompt=str(body.get("system_prompt") or ""),
                now_iso=now_iso,
            )
        )
        return JSONResponse({"thread": th}, status_code=201)

    async def handle_update_chat(request: Request) -> Response:
        tid = request.path_params["thread_id"]
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        now_iso = server.storage.clock.now().isoformat()
        updated = await server.storage.write(
            lambda tx: proj_repo.update_chat_thread(tx.conn, tid, body, now_iso=now_iso)
        )
        if updated is None:
            return error_response("not_found", f"Chat thread '{tid}' not found", 404)
        return JSONResponse({"thread": updated})

    async def handle_delete_chat(request: Request) -> Response:
        tid = request.path_params["thread_id"]
        deleted = await server.storage.write(lambda tx: proj_repo.delete_chat_thread(tx.conn, tid))
        if not deleted:
            return error_response("not_found", f"Chat thread '{tid}' not found", 404)
        return JSONResponse({"ok": True, "thread_id": tid})

    async def handle_list_chat_messages(request: Request) -> Response:
        tid = request.path_params["thread_id"]
        msgs = await server.storage.read(lambda conn: proj_repo.list_chat_messages(conn, tid, limit=200))
        return JSONResponse({"messages": msgs})

    async def handle_send_chat_message(request: Request) -> Response:
        tid = request.path_params["thread_id"]
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)
        content = str(body.get("content") or "").strip()
        if not content:
            return error_response("bad_request", "Field 'content' is required", 400)
        try:
            eng = server.engine
            if eng is None:
                return error_response("internal_error", "Engine not initialized", 500)
            res = await run_chat_turn(
                storage=server.storage,
                thread_id=tid,
                user_content=content,
                adapter_factory=eng.adapter_factory,
                secret_store=server.secret_store,
                runtime_home=server.runtime_home,
                mcp_manager=server.mcp_manager,
            )
            return JSONResponse(res)
        except ValueError as exc:
            return error_response("not_found", str(exc), 404)
        except Exception as exc:
            logger.error("Chat turn failed for thread %s: %s", tid, exc, exc_info=exc)
            return error_response("chat_error", f"{type(exc).__name__}: {exc}", 500)

    return [
        Route("/v1/projects", handle_list_projects, methods=["GET"]),
        Route("/v1/projects", handle_create_project, methods=["POST"]),
        Route("/v1/projects/{project_id}", handle_delete_project, methods=["DELETE"]),
        Route("/v1/projects/{project_id}/workflows", handle_list_workflows, methods=["GET"]),
        Route("/v1/projects/{project_id}/workflows", handle_create_workflow, methods=["POST"]),
        Route("/v1/workflows/{workflow_id}", handle_update_workflow, methods=["PUT"]),
        Route("/v1/workflows/{workflow_id}", handle_delete_workflow, methods=["DELETE"]),
        Route("/v1/projects/{project_id}/chats", handle_list_chats, methods=["GET"]),
        Route("/v1/projects/{project_id}/chats", handle_create_chat, methods=["POST"]),
        Route("/v1/chats/{thread_id}", handle_update_chat, methods=["PATCH"]),
        Route("/v1/chats/{thread_id}", handle_delete_chat, methods=["DELETE"]),
        Route("/v1/chats/{thread_id}/messages", handle_list_chat_messages, methods=["GET"]),
        Route("/v1/chats/{thread_id}/send", handle_send_chat_message, methods=["POST"]),
    ]
