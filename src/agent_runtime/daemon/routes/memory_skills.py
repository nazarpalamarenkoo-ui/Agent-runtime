from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

ParseJsonFn = Callable[[Request], Awaitable[dict[str, Any]]]
ErrorRespFn = Callable[..., JSONResponse]


def build_memory_skills_routes(
    server: Any,
    *,
    parse_json_body: ParseJsonFn,
    error_response: ErrorRespFn,
) -> list[Route]:
    async def handle_list_episodes(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)
        ws = request.query_params.get("workspace")
        limit = max(1, min(200, int(request.query_params.get("limit", "20"))))
        eps = await eng.list_episodes(workspace=ws, limit=limit)
        return JSONResponse({"episodes": [e.model_dump(mode="json") for e in eps]})

    async def handle_list_skills(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)
        ws = request.query_params.get("workspace")
        prof = request.query_params.get("profile")
        limit = max(1, min(200, int(request.query_params.get("limit", "50"))))
        sks = await eng.list_skills(workspace=ws, profile=prof, limit=limit)
        return JSONResponse({"skills": [s.model_dump(mode="json") for s in sks]})

    async def handle_add_skill(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)
        try:
            body = await parse_json_body(request)
        except Exception as exc:
            return error_response("bad_request", f"Invalid JSON body: {exc}", 400)

        slug = str(body.get("slug", "")).strip()
        title = str(body.get("title", "")).strip() or slug
        content = str(body.get("content", "")).strip()
        ws = body.get("workspace")
        prof = str(body.get("profile", "")).strip()

        if not slug or not content:
            return error_response("bad_request", "Fields 'slug' and 'content' are required", 400)

        try:
            rec = await eng.add_skill(
                slug=slug,
                title=title,
                content=content,
                workspace=str(ws) if ws else None,
                profile=prof,
            )
            return JSONResponse({"skill": rec.model_dump(mode="json")}, status_code=201)
        except Exception as exc:
            return error_response("bad_request", str(exc), 400)

    async def handle_remove_skill(request: Request) -> Response:
        eng = server.engine
        if eng is None:
            return error_response("internal_error", "Engine not initialized", 500)
        slug = request.path_params["slug"]
        ws = request.query_params.get("workspace")
        profile = request.query_params.get("profile")
        if profile is None:
            deleted = await eng.remove_skill(slug=slug, workspace=ws)
        else:
            deleted = await eng.remove_skill(slug=slug, workspace=ws, profile=profile)
        if not deleted:
            return error_response("not_found", f"Skill '{slug}' not found", 404)
        return JSONResponse({"slug": slug, "deleted": True})

    return [
        Route("/v1/memory/episodes", handle_list_episodes, methods=["GET"]),
        Route("/v1/memory/skills", handle_list_skills, methods=["GET"]),
        Route("/v1/memory/skills", handle_add_skill, methods=["POST"]),
        Route("/v1/memory/skills/{slug}", handle_remove_skill, methods=["DELETE"]),
    ]
