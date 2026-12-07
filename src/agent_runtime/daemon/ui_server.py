from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agent_runtime.daemon.discovery import is_daemon_process_alive, read_control_file
from agent_runtime.daemon.paths import tokens_dir_path

UI_DIST_DIR: Path = Path(__file__).resolve().parents[1] / "ui_dist"


def _read_daemon_target(runtime_home: Path) -> tuple[str, int, str] | None:
    info = read_control_file(runtime_home)
    if info is None or not is_daemon_process_alive(info):
        return None
    token_path = tokens_dir_path(runtime_home) / "default.token"
    if not token_path.is_file():
        return None
    token = token_path.read_text(encoding="utf-8").strip()
    return info.host or "127.0.0.1", int(info.port), token


async def _run_agentctl(
    runtime_home: Path,
    args: list[str],
    *,
    stdin_text: str | None = None,
) -> tuple[int, str, str]:
    cmd = [sys.executable, "-m", "agent_runtime.cli", "--runtime-home", str(runtime_home), *args]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    in_bytes = (stdin_text + "\n").encode("utf-8") if stdin_text is not None else None
    out_b, err_b = await proc.communicate(in_bytes)
    return (
        int(proc.returncode or 0),
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
    )


async def _read_json(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def create_ui_app(runtime_home: Path, *, ui_dist_dir: Path | None = None) -> Starlette:
    home = runtime_home.resolve()
    dist_dir = (ui_dist_dir or UI_DIST_DIR).resolve()
    default_workspace = Path.cwd() / "workspace"
    settings_path = home / "user_settings.json"

    async def handle_ui_info(request: Request) -> Response:
        target = _read_daemon_target(home)
        _, auth_out, _ = await _run_agentctl(home, ["auth", "status"])
        try:
            auth_data: Any = json.loads(auth_out)
        except Exception:
            auth_data = {"state": "UNAUTHENTICATED"}
        return JSONResponse(
            {
                "runtime_home": str(home),
                "repo_root": str(Path.cwd()),
                "default_workspace": str(default_workspace),
                "daemon_connected": target is not None,
                "daemon_port": target[1] if target is not None else None,
                "device_auth": auth_data,
            }
        )

    async def handle_user_settings_get(request: Request) -> Response:
        if settings_path.is_file():
            try:
                return JSONResponse(json.loads(settings_path.read_text(encoding="utf-8") or "{}"))
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=500)
        return JSONResponse({})

    async def handle_user_settings_post(request: Request) -> Response:
        body = await _read_json(request)
        existing: dict[str, Any] = {}
        if settings_path.is_file():
            try:
                existing = json.loads(settings_path.read_text(encoding="utf-8") or "{}")
            except Exception:
                existing = {}
        merged = {**existing, **body, "updated_at": datetime.now(timezone.utc).isoformat()}
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return JSONResponse({"ok": True, "path": str(settings_path)})

    async def handle_load_pipeline_file(request: Request) -> Response:
        body = await _read_json(request)
        raw_path = str(body.get("file_path") or "").strip()
        if not raw_path:
            return JSONResponse({"error": "file_path is required"}, status_code=400)
        resolved = Path(raw_path).expanduser().resolve()
        if not resolved.is_file():
            for cand in (
                default_workspace / raw_path,
                Path.cwd() / raw_path,
                home / raw_path,
                home / "pipelines" / raw_path,
            ):
                if cand.is_file():
                    resolved = cand.resolve()
                    break
        if not resolved.is_file():
            return JSONResponse({"error": f"File not found: {resolved}"}, status_code=404)
        try:
            spec = json.loads(resolved.read_text(encoding="utf-8"))
            return JSONResponse({"ok": True, "spec": spec, "file_path": str(resolved)})
        except Exception as exc:
            return JSONResponse({"error": f"Failed parsing JSON in {resolved}: {exc}"}, status_code=400)

    async def handle_bundle_import(request: Request) -> Response:
        body = await _read_json(request)
        bundle_path = str(body.get("bundle_path") or "").strip()
        rc, out, err = await _run_agentctl(home, ["pipeline", "import", bundle_path])
        if rc == 0:
            try:
                return JSONResponse(json.loads(out or "{}"))
            except Exception:
                return JSONResponse({"ok": True, "stdout": out})
        return JSONResponse({"error": err or "Failed importing bundle"}, status_code=400)

    async def handle_pick_workspace(request: Request) -> Response:
        if sys.platform != "win32":
            return JSONResponse({"path": None})
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$top = New-Object System.Windows.Forms.Form; $top.TopMost = $true; "
            "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$f.Description = 'Select Project Workspace Directory'; $f.ShowNewFolderButton = $true; "
            "if ($f.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $f.SelectedPath }; "
            "$top.Dispose()"
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                "powershell.exe",
                "-NoProfile",
                "-STA",
                "-WindowStyle",
                "Hidden",
                "-Command",
                ps_script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out_b, _ = await proc.communicate()
            picked = out_b.decode("utf-8", errors="replace").strip()
            return JSONResponse({"path": picked or None})
        except Exception:
            return JSONResponse({"path": None})

    async def handle_fs_dirs(request: Request) -> Response:
        body = await _read_json(request)
        current_dir = str(body.get("path") or Path.cwd()).strip() or str(Path.cwd())
        create_sub = str(body.get("create_folder") or "").strip()
        try:
            resolved = Path(current_dir).expanduser().resolve()
            if create_sub:
                safe_name = re.sub(r'[<>:"/\\|?*]', "_", create_sub)
                (resolved / safe_name).mkdir(parents=True, exist_ok=True)
            dirs = sorted(
                (
                    {"name": e.name, "path": str(e)}
                    for e in resolved.iterdir()
                    if e.is_dir() and not e.name.startswith(".")
                ),
                key=lambda item: item["name"].lower(),
            )
            parent = str(resolved.parent) if resolved.parent != resolved else None
            return JSONResponse({"current": str(resolved), "parent": parent, "dirs": dirs})
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_workspace_files(request: Request) -> Response:
        body = await _read_json(request)
        ws_dir = str(body.get("workspace") or default_workspace).strip()
        target_file = str(body.get("file") or "").strip()
        try:
            ws_root = Path(ws_dir).expanduser().resolve()
            if not ws_root.is_dir():
                return JSONResponse({"files": []})
            if target_file:
                abs_target = (ws_root / target_file).resolve()
                if not abs_target.is_relative_to(ws_root) or not abs_target.is_file():
                    return JSONResponse({"error": "File not found"}, status_code=404)
                content = abs_target.read_text(encoding="utf-8", errors="replace")[:60000]
                bak_path = ws_root / ".agent_memory" / "backups" / f"{target_file}.bak"
                backup = bak_path.read_text(encoding="utf-8", errors="replace")[:60000] if bak_path.is_file() else None
                return JSONResponse({"file": target_file, "content": content, "backup": backup, "has_backup": backup is not None})

            ignored = {".git", ".agent_memory", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
            collected: list[dict[str, Any]] = []
            for root_p, dirnames, filenames in os.walk(ws_root):
                dirnames[:] = [d for d in dirnames if d not in ignored and not d.startswith(".")]
                for fn in filenames:
                    if fn.startswith("."):
                        continue
                    full = Path(root_p) / fn
                    rel = full.relative_to(ws_root).as_posix()
                    st = full.stat()
                    bak = ws_root / ".agent_memory" / "backups" / f"{rel}.bak"
                    collected.append(
                        {"path": rel, "size_bytes": st.st_size, "mtime": st.st_mtime * 1000, "has_backup": bak.is_file()}
                    )
            collected.sort(key=lambda x: x["mtime"], reverse=True)
            return JSONResponse({"files": collected[:80]})
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_workspace_image(request: Request) -> Response:
        ws_dir = str(request.query_params.get("workspace") or default_workspace).strip()
        rel_file = str(request.query_params.get("file") or "").strip()
        try:
            ws_root = Path(ws_dir).expanduser().resolve()
            target = (ws_root / rel_file).resolve()
            if not target.is_relative_to(ws_root) or not target.is_file():
                return JSONResponse({"error": "Image not found"}, status_code=404)
            media_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
            media_type = media_types.get(target.suffix.lower())
            if media_type is None:
                return JSONResponse({"error": "Unsupported image type"}, status_code=415)
            if target.stat().st_size > 12 * 1024 * 1024:
                return JSONResponse({"error": "Image exceeds 12 MiB"}, status_code=413)
            return FileResponse(
                target,
                media_type=media_type,
                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
            )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_workspace_revert(request: Request) -> Response:
        body = await _read_json(request)
        ws_dir = str(body.get("workspace") or default_workspace).strip()
        target_file = str(body.get("file") or "").strip()
        try:
            ws_root = Path(ws_dir).expanduser().resolve()
            abs_target = (ws_root / target_file).resolve()
            bak_path = (ws_root / ".agent_memory" / "backups" / f"{target_file}.bak").resolve()
            if not abs_target.is_relative_to(ws_root) or not bak_path.is_file():
                return JSONResponse({"error": "No backup snapshot found for this file"}, status_code=404)
            restored = bak_path.read_text(encoding="utf-8")
            abs_target.write_text(restored, encoding="utf-8")
            return JSONResponse({"ok": True, "file": target_file, "bytes": len(restored)})
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_daemon_start(request: Request) -> Response:
        rc, out, err = await _run_agentctl(home, ["daemon", "start"])
        return JSONResponse({"ok": rc == 0, "stdout": out, "stderr": err}, status_code=200 if rc == 0 else 500)

    async def handle_mcp_list(request: Request) -> Response:
        rc, out, _ = await _run_agentctl(home, ["mcp", "list"])
        return Response(content=out or "{}", media_type="application/json", status_code=200 if rc == 0 else 400)

    async def handle_mcp_sync(request: Request) -> Response:
        rc, out, err = await _run_agentctl(home, ["mcp", "sync"])
        if rc == 0 and out.strip():
            return Response(content=out, media_type="application/json", status_code=200)
        return JSONResponse({"error": err or "MCP sync failed"}, status_code=400)

    async def _available_secret_refs() -> set[str]:
        rc, out, _ = await _run_agentctl(home, ["secrets", "list"])
        if rc != 0:
            return set()
        try:
            data = json.loads(out or "{}")
            return {
                str(item.get("credentials_ref"))
                for item in data.get("secrets", [])
                if isinstance(item, dict) and item.get("credentials_ref")
            }
        except (TypeError, ValueError):
            return set()

    async def handle_mcp_add(request: Request) -> Response:
        body = await _read_json(request)
        slug = str(body.get("slug") or "").strip()
        command = str(body.get("command") or "").strip()
        operations = str(body.get("operations") or "read:read").strip()
        working_dir = str(body.get("working_dir") or "none").strip()
        startup_timeout = str(body.get("startup_timeout") or 15)
        discover = bool(body.get("discover"))
        raw_envs = [s.strip() for s in re.split(r"[\n,]+", str(body.get("env") or "")) if s.strip()]
        raw_args = (
            [str(x) for x in body["args"]]
            if isinstance(body.get("args"), list)
            else str(body.get("args") or "").split()
        )
        cli_args = ["mcp", "add", slug, command, "--working-dir", working_dir, "--startup-timeout", startup_timeout, "--yes"]
        cli_args += ["--discover"] if discover else ["--operations", operations]
        for pair in raw_envs:
            cli_args += ["--env", pair]
        if raw_args:
            cli_args += ["--", *raw_args]
        rc, out, err = await _run_agentctl(home, cli_args)
        return JSONResponse({"ok": rc == 0, "stdout": out, "error": err}, status_code=200 if rc == 0 else 400)

    async def handle_mcp_add_notion(request: Request) -> Response:
        # The adapter is shipped with this application; use the exact Python
        # interpreter running the daemon rather than relying on PATH's `python`.
        # Registering must not require credentials to exist yet: absent secrets
        # are omitted from the subprocess environment and the adapter reports an
        # auth-specific error only when a Notion operation is actually invoked.
        refs = await _available_secret_refs()
        cli_args = [
            "mcp", "add", "notion", sys.executable,
            "--working-dir", "none", "--startup-timeout", "15", "--yes",
            "--operations", "search:read,get_page:read,create_page:write",
            "--", "-m", "agent_runtime.tools.notion_mcp_server",
        ]
        if "notion_api_token" in refs:
            cli_args[cli_args.index("--"):cli_args.index("--")] = ["--env", "NOTION_TOKEN=notion_api_token"]
        rc, out, err = await _run_agentctl(home, cli_args)
        return JSONResponse({
            "ok": rc == 0,
            "stdout": out,
            "error": err,
            "credentials_configured": "notion_api_token" in refs,
        }, status_code=200 if rc == 0 else 400)

    async def handle_mcp_add_gmail(request: Request) -> Response:
        refs = await _available_secret_refs()
        cli_args = [
            "mcp", "add", "gmail", sys.executable,
            "--working-dir", "none", "--startup-timeout", "15", "--yes",
            "--operations", "search_emails:read,read_email:read,create_draft:write",
            "--", "-m", "agent_runtime.tools.gmail_mcp_server",
        ]
        gmail_env: list[str] = []
        if "google_oauth_client_id" in refs:
            gmail_env += ["--env", "GOOGLE_CLIENT_ID=google_oauth_client_id"]
        if "google_oauth_client_secret" in refs:
            gmail_env += ["--env", "GOOGLE_CLIENT_SECRET=google_oauth_client_secret"]
        cli_args[cli_args.index("--"):cli_args.index("--")] = gmail_env
        rc, out, err = await _run_agentctl(home, cli_args)
        configured = {"google_oauth_client_id", "google_oauth_client_secret"}.issubset(refs)
        return JSONResponse({
            "ok": rc == 0,
            "stdout": out,
            "error": err,
            "credentials_configured": configured,
        }, status_code=200 if rc == 0 else 400)

    async def handle_mcp_probe(request: Request) -> Response:
        body = await _read_json(request)
        slug = str(body.get("slug") or "probe").strip() or "probe"
        command = str(body.get("command") or "").strip()
        working_dir = str(body.get("working_dir") or "none").strip()
        startup_timeout = str(body.get("startup_timeout") or 25)
        raw_envs = [s.strip() for s in re.split(r"[\n,]+", str(body.get("env") or "")) if s.strip()]
        raw_args = (
            [str(x) for x in body["args"]]
            if isinstance(body.get("args"), list)
            else str(body.get("args") or "").split()
        )
        cli_args = ["mcp", "probe", slug, command, "--working-dir", working_dir, "--startup-timeout", startup_timeout]
        for pair in raw_envs:
            cli_args += ["--env", pair]
        if raw_args:
            cli_args += ["--", *raw_args]
        rc, out, err = await _run_agentctl(home, cli_args)
        if rc == 0 and out.strip():
            return Response(content=out, media_type="application/json", status_code=200)
        return JSONResponse({"error": err or "MCP probe failed"}, status_code=400)

    async def handle_mcp_remove(request: Request) -> Response:
        body = await _read_json(request)
        rc, out, err = await _run_agentctl(home, ["mcp", "remove", str(body.get("slug") or "").strip()])
        return JSONResponse({"ok": rc == 0, "stdout": out, "error": err}, status_code=200 if rc == 0 else 400)

    async def handle_mcp_test(request: Request) -> Response:
        body = await _read_json(request)
        cli_args = ["mcp", "test", str(body.get("slug") or "").strip()]
        ws = str(body.get("workspace") or "").strip()
        if ws:
            cli_args += ["--workspace", ws]
        rc, out, err = await _run_agentctl(home, cli_args)
        if rc == 0 and out.strip():
            return Response(content=out, media_type="application/json", status_code=200)
        return JSONResponse({"error": err or "MCP test failed"}, status_code=400)

    async def handle_secrets_list(request: Request) -> Response:
        _, out, _ = await _run_agentctl(home, ["secrets", "list"])
        return Response(content=out or '{"secrets":[]}', media_type="application/json", status_code=200)

    async def handle_secrets_set(request: Request) -> Response:
        body = await _read_json(request)
        cred_ref = str(body.get("credentials_ref") or "").strip()
        hosts = str(body.get("hosts") or "").strip()
        secret_val = str(body.get("secret") or "").strip()
        rc, out, err = await _run_agentctl(home, ["secrets", "set", cred_ref, "--hosts", hosts, "--stdin"], stdin_text=secret_val)
        return JSONResponse({"ok": rc == 0, "stdout": out, "error": err}, status_code=200 if rc == 0 else 400)

    async def handle_secrets_delete(request: Request) -> Response:
        body = await _read_json(request)
        rc, _, _ = await _run_agentctl(home, ["secrets", "delete", str(body.get("credentials_ref") or "").strip()])
        return JSONResponse({"ok": rc == 0}, status_code=200 if rc == 0 else 400)

    async def handle_auth_login(request: Request) -> Response:
        body = await _read_json(request)
        token = str(body.get("token") or "").strip()
        backend_url = str(body.get("backend_url") or "").strip()
        cli_args = ["auth", "login", "--token", token]
        if backend_url:
            cli_args += ["--backend-url", backend_url]
        rc, out, err = await _run_agentctl(home, cli_args)
        if rc == 0 and out.strip():
            return Response(content=out, media_type="application/json", status_code=200)
        return JSONResponse({"error": err or "Login failed"}, status_code=400)

    async def handle_auth_logout(request: Request) -> Response:
        _, out, _ = await _run_agentctl(home, ["auth", "logout"])
        return Response(content=out or "{}", media_type="application/json", status_code=200)

    async def handle_v1_proxy(request: Request) -> Response:
        target = _read_daemon_target(home)
        if target is None:
            return JSONResponse(
                {"error": {"code": "daemon_unavailable", "message": f"Daemon is not running in {home}."}},
                status_code=503,
            )
        host, port, token = target
        path_with_query = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        upstream_url = f"http://{host}:{port}{path_with_query}"
        headers = {
            "Host": f"{host}:{port}",
            "Authorization": f"Bearer {token}",
            "Accept": request.headers.get("accept", "application/json"),
        }
        if "content-type" in request.headers:
            headers["Content-Type"] = request.headers["content-type"]
        if "last-event-id" in request.headers:
            headers["Last-Event-ID"] = request.headers["last-event-id"]

        is_sse = "stream" in request.url.path or "text/event-stream" in headers["Accept"]
        if is_sse:
            client = httpx.AsyncClient(timeout=None, trust_env=False)
            req = client.build_request(request.method, upstream_url, headers=headers)
            resp = await client.send(req, stream=True)

            async def _iter_sse():
                try:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                finally:
                    await resp.aclose()
                    await client.aclose()

            return StreamingResponse(
                _iter_sse(),
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "text/event-stream"),
            )

        body = await request.body()
        try:
            async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
                resp = await client.request(request.method, upstream_url, content=body, headers=headers)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except httpx.HTTPError as exc:
            return JSONResponse({"error": {"code": "proxy_error", "message": str(exc)}}, status_code=502)

    async def handle_spa_fallback(request: Request) -> Response:
        index_html = dist_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return JSONResponse({"error": f"Built UI not found at {dist_dir}. Run 'npm run build' in ui/."}, status_code=404)

    routes: list[Any] = [
        Route("/__ui/info", handle_ui_info, methods=["GET"]),
        Route("/__ui/user-settings", handle_user_settings_get, methods=["GET"]),
        Route("/__ui/user-settings", handle_user_settings_post, methods=["POST"]),
        Route("/__ui/pipeline/load-file", handle_load_pipeline_file, methods=["POST"]),
        Route("/__ui/bundle/import", handle_bundle_import, methods=["POST"]),
        Route("/__ui/pick-workspace", handle_pick_workspace, methods=["POST"]),
        Route("/__ui/fs/dirs", handle_fs_dirs, methods=["POST"]),
        Route("/__ui/workspace/files", handle_workspace_files, methods=["POST"]),
        Route("/__ui/workspace/image", handle_workspace_image, methods=["GET"]),
        Route("/__ui/workspace/revert", handle_workspace_revert, methods=["POST"]),
        Route("/__ui/daemon/start", handle_daemon_start, methods=["POST"]),
        Route("/__ui/mcp/list", handle_mcp_list, methods=["GET"]),
        Route("/__ui/mcp/sync", handle_mcp_sync, methods=["POST"]),
        Route("/__ui/mcp/add", handle_mcp_add, methods=["POST"]),
        Route("/__ui/mcp/add-notion", handle_mcp_add_notion, methods=["POST"]),
        Route("/__ui/mcp/add-gmail", handle_mcp_add_gmail, methods=["POST"]),
        Route("/__ui/mcp/probe", handle_mcp_probe, methods=["POST"]),
        Route("/__ui/mcp/remove", handle_mcp_remove, methods=["POST"]),
        Route("/__ui/mcp/test", handle_mcp_test, methods=["POST"]),
        Route("/__ui/secrets/list", handle_secrets_list, methods=["GET"]),
        Route("/__ui/secrets/set", handle_secrets_set, methods=["POST"]),
        Route("/__ui/secrets/delete", handle_secrets_delete, methods=["POST"]),
        Route("/__ui/auth/login", handle_auth_login, methods=["POST"]),
        Route("/__ui/auth/logout", handle_auth_logout, methods=["POST"]),
        Route("/v1/{path:path}", handle_v1_proxy, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]),
    ]

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        routes.append(Mount("/assets", app=StaticFiles(directory=str(assets_dir)), name="ui_assets"))
    routes.append(Route("/{path:path}", handle_spa_fallback, methods=["GET"]))
    routes.append(Route("/", handle_spa_fallback, methods=["GET"]))

    return Starlette(routes=routes)
