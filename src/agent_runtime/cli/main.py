import argparse
from collections.abc import Sequence
import getpass
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import psutil

from agent_runtime.cli.client import (
    ControlApiError,
    ControlClient,
    DaemonUnavailableError,
    ExitCode,
    map_run_status_to_exit_code,
)
from agent_runtime.common.secrets import KeyringSecretStore
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.daemon.discovery import is_daemon_process_alive, read_control_file
from agent_runtime.daemon.lifecycle import run_daemon_process, spawn_daemon_background
from agent_runtime.daemon.lock import DaemonAlreadyRunningError
from agent_runtime.daemon.paths import (
    control_json_path,
    logs_dir_path,
    mcp_recipes_path,
    resolve_runtime_home,
)
from agent_runtime.mcp.contracts import BUILTIN_MCP_DOCS, McpRecipe, WorkingDirKind
from agent_runtime.mcp.recipes import (
    ResolvedRecipe,
    compute_executable_sha256,
    safe_find_executable,
)
from agent_runtime.mcp.session import McpSession
from agent_runtime.packaging.bundle import (
    BundleError,
    export_pipeline_bundle,
    export_runtime_data,
    import_pipeline_bundle,
    purge_runtime_data,
)
from agent_runtime.platform.auth import PlatformAuthManager
from agent_runtime.validation.issues import format_path
from agent_runtime.validation.loader import load_pipeline_file
from agent_runtime.validation.schema_resolver import FileSchemaResolver, extract_pipeline_schemas

TERMINAL_OR_PAUSE_RUN_STATUSES = frozenset({
    "succeeded",
    "failed",
    "cancelled",
    "waiting_for_approval",
    "paused_auth",
})


def _ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _follow_run(client: ControlClient, run_id: str, initial_after: int = 0) -> int:
    last_seq = initial_after
    reconnect_delays = (0.2, 0.5, 1.0, 2.0)
    attempt = 0

    try:
        while True:
            try:
                for ev in client.stream_events(run_id, last_event_id=last_seq):
                    attempt = 0
                    last_seq = int(ev.get("seq", last_seq))
                    ev_type = ev.get("type", "")
                    node_id = ev.get("node_id") or "-"
                    data = ev.get("data") or {}
                    print(f"[{last_seq}] {ev_type} (node={node_id}) {json.dumps(data, ensure_ascii=False)}")

                    if ev_type == "run.transition" and isinstance(data, dict):
                        to_status = data.get("to_status", "")
                        if to_status in TERMINAL_OR_PAUSE_RUN_STATUSES:
                            detail = client.get_run(run_id)
                            if to_status == "succeeded" and detail.get("output") is not None:
                                print("Output:")
                                _print_json(detail["output"])
                            elif detail.get("error"):
                                print("Error:", detail["error"], file=sys.stderr)
                            has_indet = any(n.get("status") == "indeterminate" for n in detail.get("nodes", []))
                            return map_run_status_to_exit_code(to_status, has_indeterminate=has_indet)

                detail = client.get_run(run_id)
                st = detail.get("run", {}).get("status", "")
                has_indet = any(n.get("status") == "indeterminate" for n in detail.get("nodes", []))
                if st in TERMINAL_OR_PAUSE_RUN_STATUSES or has_indet:
                    return map_run_status_to_exit_code(st, has_indeterminate=has_indet)

                if attempt >= len(reconnect_delays):
                    return map_run_status_to_exit_code(st, has_indeterminate=has_indet)
                time.sleep(reconnect_delays[attempt])
                attempt += 1

            except DaemonUnavailableError:
                if attempt >= len(reconnect_delays):
                    raise
                time.sleep(reconnect_delays[attempt])
                attempt += 1
    except KeyboardInterrupt:
        print(f"\nDetached from event stream (run '{run_id}' continues in background).")
        return int(ExitCode.OK)


def _cmd_daemon(args: argparse.Namespace, client: ControlClient, home: Path) -> int:
    sub = args.daemon_cmd
    if sub == "run":
        return run_daemon_process(runtime_home=home)

    if sub == "start":
        existing = read_control_file(home)
        if existing is not None and is_daemon_process_alive(existing):
            print("Daemon is already running; restarting it...", file=sys.stderr)
            stop_args = argparse.Namespace(
                daemon_cmd="stop",
                drain_timeout=float(getattr(args, "drain_timeout", 2.0)),
                force=False,
                quiet=True,
            )
            stop_code = _cmd_daemon(stop_args, client, home)
            if stop_code != int(ExitCode.OK):
                return stop_code
        try:
            info = spawn_daemon_background(runtime_home=home)
            _print_json(info.model_dump(mode="json"))
            return int(ExitCode.OK)
        except DaemonAlreadyRunningError as exc:
            print(str(exc), file=sys.stderr)
            return int(ExitCode.DAEMON_UNAVAILABLE)

    if sub == "status":
        st = client.status()
        _print_json(st)
        return int(ExitCode.OK)

    if sub == "stop":
        def _kill_tree(pid: int, expected_create_time: float | None = None) -> None:
            try:
                proc = psutil.Process(pid)
                if expected_create_time is not None and abs(proc.create_time() - expected_create_time) >= 1.5:
                    return
                children = proc.children(recursive=True)
                for ch in children:
                    try:
                        ch.terminate()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                try:
                    proc.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                _, alive = psutil.wait_procs([*children, proc], timeout=2.5)
                for p_alive in alive:
                    try:
                        p_alive.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                psutil.wait_procs(alive, timeout=2.0)
            except psutil.NoSuchProcess:
                pass

        def _wait_port_closed(host: str, port: int, timeout_s: float = 3.0) -> None:
            import socket
            end_t = time.monotonic() + timeout_s
            while time.monotonic() < end_t:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.2)
                    if s.connect_ex((host, port)) != 0:
                        return
                time.sleep(0.05)

        info_before = read_control_file(home)
        if info_before is None or not is_daemon_process_alive(info_before):
            if control_json_path(home).exists():
                try:
                    control_json_path(home).unlink()
                except OSError:
                    pass
            print("Daemon is not running.", file=sys.stderr)
            return int(ExitCode.DAEMON_UNAVAILABLE)

        if args.force and args.drain_timeout == 0.0:
            try:
                _kill_tree(info_before.pid, float(info_before.create_time))
                _wait_port_closed(info_before.host, int(info_before.port))
                if control_json_path(home).exists():
                    control_json_path(home).unlink()
                _print_json({"status": "force_killed", "pid": info_before.pid})
                return int(ExitCode.OK)
            except Exception as exc:
                print(f"ERROR force stopping daemon: {exc}", file=sys.stderr)
                return int(ExitCode.ERROR)

        try:
            res = client.shutdown(drain_timeout=float(args.drain_timeout))
            if not getattr(args, "quiet", False):
                _print_json(res)
        except Exception as exc:
            print(f"WARN: graceful shutdown request failed ({exc}); terminating daemon process tree...", file=sys.stderr)

        wait_limit = max(5.0, float(args.drain_timeout) + 5.0)
        deadline = time.monotonic() + wait_limit
        while time.monotonic() < deadline:
            c_info = read_control_file(home)
            still_alive = (
                is_daemon_process_alive(info_before)
                if info_before.pid != os.getpid()
                else False
            )
            if c_info is None and not still_alive:
                _wait_port_closed(info_before.host, int(info_before.port))
                return int(ExitCode.OK)
            time.sleep(0.05)

        # Graceful shutdown timed out (e.g. open SSE stream or lingering Windows child process):
        # terminate the full process tree so no zombie keeps holding the daemon port.
        try:
            _kill_tree(info_before.pid, float(info_before.create_time))
            _wait_port_closed(info_before.host, int(info_before.port))
            if control_json_path(home).exists():
                control_json_path(home).unlink()
            _print_json({"status": "terminated_after_timeout", "pid": info_before.pid})
            return int(ExitCode.OK)
        except Exception as exc:
            print(f"ERROR terminating daemon after timeout: {exc}", file=sys.stderr)
            return int(ExitCode.ERROR)

    if sub == "logs":
        log_dir = logs_dir_path(home)
        log_files = sorted(log_dir.glob("daemon_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not log_files:
            print("No daemon log files found.", file=sys.stderr)
            return int(ExitCode.ERROR)
        lines = log_files[0].read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-int(args.tail) :]:
            print(line)
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _cmd_auth(args: argparse.Namespace, home: Path) -> int:
    auth_mgr = PlatformAuthManager(home)
    sub = args.auth_cmd

    if sub == "status":
        st = auth_mgr.get_status()
        _print_json(st.model_dump(mode="json"))
        return int(ExitCode.OK) if st.state.value == "AUTHENTICATED" else int(ExitCode.HUMAN_ATTENTION_REQUIRED)

    if sub == "login":
        raw_token = args.token
        if not raw_token:
            if args.stdin:
                raw_token = sys.stdin.readline().strip()
            else:
                raw_token = getpass.getpass("Paste platform device access token: ").strip()
        if not raw_token:
            print("ERROR: Device token cannot be empty.", file=sys.stderr)
            return int(ExitCode.ERROR)
        try:
            st = auth_mgr.login_with_token(
                raw_token,
                backend_url=args.backend_url,
                config_bundle_id=args.bundle_id,
            )
            _print_json(st.model_dump(mode="json"))
            return int(ExitCode.OK)
        except Exception as exc:
            print(f"ERROR: Failed to authenticate device: {exc}", file=sys.stderr)
            return int(ExitCode.ERROR)

    if sub == "logout":
        st = auth_mgr.logout()
        _print_json(st.model_dump(mode="json"))
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _cmd_pipeline(args: argparse.Namespace, home: Path) -> int:
    sub = args.pipeline_cmd
    if sub == "validate":
        file_path = Path(args.pipeline_file)
        schema_dir = Path(args.schema_dir) if args.schema_dir else None
        res = load_pipeline_file(file_path, schema_dir=schema_dir)

        for warn in res.report.warnings:
            print(f"WARNING {format_path(warn.path)} [{warn.code.value}]: {warn.message}")

        if not res.ok:
            for err in res.report.errors:
                print(f"ERROR {format_path(err.path)} [{err.code.value}]: {err.message}", file=sys.stderr)
            return int(ExitCode.ERROR)

        print(f"Pipeline '{file_path}' is valid.")
        return int(ExitCode.OK)

    if sub == "export":
        try:
            manifest = export_pipeline_bundle(
                args.pipeline_file,
                args.output,
                schema_dir=args.schema_dir,
                skills_dir=args.skills_dir,
                runtime_home=home,
            )
            _print_json({
                "status": "exported",
                "output": str(Path(args.output).resolve()),
                "bundle_id": manifest.bundle_id,
                "files_count": len(manifest.files),
            })
            return int(ExitCode.OK)
        except BundleError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return int(ExitCode.ERROR)

    if sub == "import":
        target_dir = (
            Path(args.target_dir).resolve()
            if args.target_dir
            else (home / "pipelines" / Path(args.bundle_file).stem)
        )
        try:
            spec, manifest, pipe_file = import_pipeline_bundle(
                args.bundle_file,
                target_dir,
                runtime_home=home,
            )
            _print_json({
                "status": "imported",
                "bundle_id": manifest.bundle_id,
                "pipeline_file": str(pipe_file),
                "required_tools": [t.model_dump(mode="json") for t in manifest.required_tools],
                "required_skills": list(manifest.required_skills),
            })
            return int(ExitCode.OK)
        except BundleError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return int(ExitCode.ERROR)

    return int(ExitCode.ERROR)


def _cmd_data(args: argparse.Namespace, home: Path) -> int:
    sub = args.data_cmd
    if sub == "export":
        out_path = export_runtime_data(home, args.output)
        _print_json({"status": "exported", "output": str(out_path)})
        return int(ExitCode.OK)

    if sub == "purge":
        if not args.yes:
            ans = input(f"Confirm purging all run history and memory in '{home}'? [y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                print("Aborted data purge.", file=sys.stderr)
                return int(ExitCode.ERROR)
        stats = purge_runtime_data(home)
        _print_json({"status": "purged", **stats})
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _cmd_run(args: argparse.Namespace, client: ControlClient) -> int:
    pipeline_path = Path(args.pipeline_file).resolve()
    schema_dir = Path(args.schema_dir).resolve() if args.schema_dir else pipeline_path.parent
    resolver = FileSchemaResolver(schema_dir)

    load_res = load_pipeline_file(pipeline_path, resolver=resolver)
    if not load_res.ok or load_res.spec is None:
        for err in load_res.report.errors:
            print(f"ERROR {format_path(err.path)} [{err.code.value}]: {err.message}", file=sys.stderr)
        return int(ExitCode.ERROR)

    run_input: Any = {}
    if args.input:
        inp_str = str(args.input).strip()
        if inp_str.startswith("{") or inp_str.startswith("["):
            run_input = json.loads(inp_str)
        else:
            run_input = json.loads(Path(inp_str).read_text(encoding="utf-8"))

    schemas_snap = {
        k: dict(v) for k, v in extract_pipeline_schemas(load_res.spec.nodes, resolver).items()
    }
    raw_spec = load_res.spec.model_dump(mode="json", by_alias=True)
    if getattr(args, "interactive", False):
        raw_spec["interactive_review"] = True
    created = client.start_run(
        raw_spec,
        run_input,
        workspace=str(Path(args.workspace).resolve()) if args.workspace else None,
        run_id=args.run_id,
        pinned=bool(args.pinned),
        schemas=schemas_snap,
    )
    run_id = created["run_id"]

    if args.follow:
        return _follow_run(client, run_id, initial_after=0)

    if args.wait:
        while True:
            detail = client.get_run(run_id)
            st = detail["run"]["status"]
            has_indet = any(n.get("status") == "indeterminate" for n in detail.get("nodes", []))
            if st in TERMINAL_OR_PAUSE_RUN_STATUSES or has_indet:
                _print_json(detail)
                return map_run_status_to_exit_code(st, has_indeterminate=has_indet)
            time.sleep(0.1)

    _print_json(created)
    return int(ExitCode.OK)


def _cmd_runs(args: argparse.Namespace, client: ControlClient) -> int:
    sub = args.runs_cmd
    if sub == "list":
        runs_list = client.list_runs(status=args.status, limit=args.limit)
        _print_json({"runs": runs_list})
        return int(ExitCode.OK)

    if sub == "inspect":
        detail = client.get_run(args.run_id)
        _print_json(detail)
        st = detail["run"]["status"]
        has_indet = any(n.get("status") == "indeterminate" for n in detail.get("nodes", []))
        return map_run_status_to_exit_code(st, has_indeterminate=has_indet)

    if sub == "events":
        if args.follow:
            return _follow_run(client, args.run_id, initial_after=args.after)
        evs = client.get_events(args.run_id, after=args.after, limit=args.limit)
        _print_json({"events": evs})
        return int(ExitCode.OK)

    if sub == "cancel":
        res = client.cancel_run(args.run_id)
        _print_json(res)
        st = res["run"]["status"]
        has_indet = any(n.get("status") == "indeterminate" for n in res.get("nodes", []))
        return map_run_status_to_exit_code(st, has_indeterminate=has_indet)

    if sub == "resume":
        res = client.resume_run(args.run_id)
        if args.follow:
            return _follow_run(client, args.run_id)
        _print_json(res)
        return int(ExitCode.OK)

    if sub == "approve":
        mod_args = json.loads(args.modified_args) if getattr(args, "modified_args", None) else None
        if getattr(args, "finish", False):
            mod_args = {**(mod_args or {}), "finish": True}
        if getattr(args, "targets", None):
            t_list = [x.strip() for x in args.targets.split(",") if x.strip()]
            if t_list:
                mod_args = {**(mod_args or {}), "target_nodes": t_list}
        res = client.approve_run(
            args.run_id,
            node_id=args.node,
            comment=args.comment,
            feedback=getattr(args, "feedback", None),
            modified_args=mod_args,
            iteration=args.iteration or 1,
        )

        if args.follow:
            return _follow_run(client, args.run_id)
        if args.wait:
            while True:
                detail = client.get_run(args.run_id)
                st = detail["run"]["status"]
                has_indet = any(n.get("status") == "indeterminate" for n in detail.get("nodes", []))
                if st in TERMINAL_OR_PAUSE_RUN_STATUSES or has_indet:
                    _print_json(detail)
                    return map_run_status_to_exit_code(st, has_indeterminate=has_indet)
                time.sleep(0.1)
        _print_json(res)
        return int(ExitCode.OK)

    if sub == "reject":
        res = client.reject_run(
            args.run_id,
            node_id=args.node,
            comment=args.comment,
        )
        _print_json(res)
        st = res["run"]["status"]
        return map_run_status_to_exit_code(st)

    if sub == "resolve":
        out_val = json.loads(args.output) if args.output else None
        res = client.resolve_node(
            args.run_id,
            args.node_id,
            args.action,
            comment=args.comment,
            output=out_val,
        )
        if args.follow:
            return _follow_run(client, args.run_id)
        _print_json(res)
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _load_or_init_recipes_dict(recipes_file: Path) -> dict[str, Any]:
    if not recipes_file.exists():
        return {"schema_version": 1, "recipes": {}}
    data = json.loads(recipes_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"schema_version": 1, "recipes": {}}
    data.setdefault("schema_version", 1)
    data.setdefault("recipes", {})
    return data


def _guess_tool_effect(op_name: str) -> ToolEffect:
    low = op_name.lower()
    if low.startswith((
        "get_", "list_", "read_", "search_", "fetch_", "find_", "lookup",
        "look", "check_", "grep", "preview_", "browser_open", "browser_snapshot", "call_get",
    )):
        return ToolEffect.read
    if low.startswith((
        "delete_", "remove_", "drop_", "exec", "run_", "send_", "submit_",
        "call_mutate", "execute_",
    )):
        return ToolEffect.destructive
    return ToolEffect.write


def _parse_env_pairs(raw_envs: Sequence[str] | None) -> dict[str, str]:
    env_map: dict[str, str] = {}
    for item in raw_envs or ():
        if "=" not in item:
            raise ValueError(f"Invalid --env '{item}': expected VAR=credentials_ref")
        k, v = item.split("=", 1)
        env_map[k.strip()] = v.strip()
    return env_map


def _probe_mcp_server_metadata(
    slug: str,
    exec_path: Path,
    cmd_args: tuple[str, ...],
    working_dir: WorkingDirKind,
    env_map: dict[str, str],
    startup_timeout: float,
) -> list[dict[str, Any]]:
    import asyncio

    probe_recipe = McpRecipe(
        slug=slug,
        version="1.0.0",
        command=str(exec_path),
        args=cmd_args,
        env=env_map,  # type: ignore[arg-type]
        working_dir=working_dir,
        operations={"_probe": ToolEffect.read},  # type: ignore[arg-type]
        startup_timeout_seconds=startup_timeout,
    )

    async def _run_probe(ws_dir: Path | None) -> list[dict[str, Any]]:
        sess = McpSession(
            ResolvedRecipe(recipe=probe_recipe, resolved_executable=exec_path),
            secret_store=KeyringSecretStore(),
            workspace_dir=ws_dir,
        )
        try:
            await sess.start()
            tools = await sess.list_tools()
            out: list[dict[str, Any]] = []
            for t in tools:
                t_name = getattr(t, "name", str(t))
                t_desc = (getattr(t, "description", "") or "").strip()
                t_schema = getattr(t, "input_schema", getattr(t, "inputSchema", {})) or {}
                out.append({
                    "name": t_name,
                    "description": t_desc,
                    "input_schema": t_schema,
                })
            return out
        finally:
            await sess.close()

    if working_dir == WorkingDirKind.workspace:
        with tempfile.TemporaryDirectory(prefix="mcp_probe_ws_") as tmp_ws:
            return asyncio.run(_run_probe(Path(tmp_ws).resolve()))
    return asyncio.run(_run_probe(None))


def _synthesize_recipe_docs(
    slug: str,
    ops_map: dict[str, ToolEffect],
    tools_meta: list[dict[str, Any]] | None = None,
    existing_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds normalized description, usage_guide, operation_hints, and examples."""
    builtin = BUILTIN_MCP_DOCS.get(slug, {})
    prev = existing_raw or {}

    hints: dict[str, str] = {}
    for k, v in (builtin.get("operation_hints") or {}).items():
        if k in ops_map:
            hints[k] = str(v)
    for k, v in (prev.get("operation_hints") or {}).items():
        if k in ops_map and str(v).strip():
            hints.setdefault(k, str(v).strip())

    auto_examples: list[str] = []
    if tools_meta:
        for tm in tools_meta:
            tname = str(tm.get("name", ""))
            if tname not in ops_map:
                continue
            tdesc = " ".join(str(tm.get("description") or "").split())
            schema = tm.get("input_schema") if isinstance(tm.get("input_schema"), dict) else {}
            req_fields = schema.get("required") if isinstance(schema.get("required"), list) else []
            req_str = f" (required: {', '.join(str(r) for r in req_fields)})" if req_fields else ""
            if tname not in hints and tdesc:
                first_line = tdesc.split("Args:", 1)[0].strip()
                hints[tname] = f"{first_line[:180]}{req_str}".strip()

            if req_fields and len(auto_examples) < 3:
                sample_args = {str(r): f"<{r}>" for r in req_fields[:3]}
                auto_examples.append(f"{slug}__{tname}({json.dumps(sample_args, ensure_ascii=False)})")

    description = str(prev.get("description") or builtin.get("description") or "").strip()
    if not description:
        description = f"Local MCP server '{slug}' providing operations: {', '.join(ops_map.keys())}."

    usage_guide = str(prev.get("usage_guide") or builtin.get("usage_guide") or "").strip()
    if not usage_guide:
        read_ops = [op for op, eff in ops_map.items() if eff == ToolEffect.read]
        mut_ops = [op for op, eff in ops_map.items() if eff != ToolEffect.read]
        parts: list[str] = []
        if read_ops:
            parts.append(f"1. READ/INSPECT FIRST: {', '.join(read_ops)} (auto-allowed).")
        if mut_ops:
            parts.append(f"2. MUTATE/EXECUTE: {', '.join(mut_ops)} (audited; destructive ops require HITL approval if enabled).")
        usage_guide = "\n".join(parts)

    examples = (
        list(builtin.get("examples") or ())
        or list(prev.get("examples") or ())
        or auto_examples
    )

    return {
        "description": description[:1000],
        "usage_guide": usage_guide[:4000],
        "operation_hints": hints,
        "examples": tuple(str(x) for x in examples[:6]),
    }


def _register_mcp_recipe(
    *,
    home: Path,
    client: ControlClient,
    slug: str,
    server_command: str,
    cmd_args: tuple[str, ...],
    working_dir: WorkingDirKind,
    env_map: dict[str, str],
    startup_timeout: float,
    tool_timeout: float,
    discover: bool,
    operations_str: str,
    version: str = "1.0.0",
) -> dict[str, Any]:
    recipes_file = mcp_recipes_path(home)
    exec_path, err_msg = safe_find_executable(server_command)
    if exec_path is None:
        raise ValueError(err_msg or f"Executable '{server_command}' not found")

    exe_sha256 = compute_executable_sha256(exec_path)
    data = _load_or_init_recipes_dict(recipes_file)
    existing_raw = data["recipes"].get(slug) if isinstance(data["recipes"].get(slug), dict) else None

    ops_map: dict[str, ToolEffect] = {}
    tools_meta: list[dict[str, Any]] | None = None

    if discover:
        tools_meta = _probe_mcp_server_metadata(
            slug,
            exec_path,
            cmd_args,
            working_dir,
            env_map,
            startup_timeout,
        )
        for tm in tools_meta:
            tname = str(tm["name"])
            if "__" in tname or len(f"{slug}__{tname}") > 64:
                continue
            ops_map[tname] = _guess_tool_effect(tname)
        if not ops_map:
            raise ValueError(f"--discover found no compatible tools on MCP server '{slug}'.")
    else:
        for op_pair in operations_str.split(","):
            op_pair = op_pair.strip()
            if not op_pair:
                continue
            if ":" in op_pair:
                op_name, eff_str = op_pair.split(":", 1)
                ops_map[op_name.strip()] = ToolEffect(eff_str.strip())
            else:
                ops_map[op_pair] = ToolEffect.read

    docs = _synthesize_recipe_docs(slug, ops_map, tools_meta=tools_meta, existing_raw=existing_raw)

    recipe = McpRecipe(
        slug=slug,
        version=version,
        content_hash=exe_sha256,
        command=str(exec_path),
        args=cmd_args,
        env=env_map,  # type: ignore[arg-type]
        working_dir=working_dir,
        operations=ops_map,  # type: ignore[arg-type]
        description=docs["description"],
        usage_guide=docs["usage_guide"],
        operation_hints=docs["operation_hints"],
        examples=docs["examples"],
        startup_timeout_seconds=startup_timeout,
        tool_timeout_seconds=tool_timeout,
    )
    data["recipes"][slug] = recipe.model_dump(mode="json")
    recipes_file.parent.mkdir(parents=True, exist_ok=True)
    recipes_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        client.reload_mcp()
    except DaemonUnavailableError:
        pass
    return {"slug": slug, "operations": list(ops_map.keys()), "has_docs": bool(docs["usage_guide"])}


def _cmd_mcp(args: argparse.Namespace, client: ControlClient, home: Path) -> int:
    recipes_file = mcp_recipes_path(home)
    sub = args.mcp_cmd

    if sub == "list":
        data = _load_or_init_recipes_dict(recipes_file)
        _print_json(data["recipes"])
        return int(ExitCode.OK)

    if sub == "probe":
        exec_path, err_msg = safe_find_executable(args.server_command)
        if exec_path is None:
            print(f"ERROR: {err_msg}", file=sys.stderr)
            return int(ExitCode.ERROR)
        env_map = _parse_env_pairs(getattr(args, "env", None))
        tools_meta = _probe_mcp_server_metadata(
            args.slug,
            exec_path,
            tuple(args.cmd_args or ()),
            WorkingDirKind(args.working_dir),
            env_map,
            float(args.startup_timeout),
        )
        suggested: dict[str, str] = {}
        ops_eff: dict[str, ToolEffect] = {}
        skipped: list[str] = []
        for tm in tools_meta:
            tname = str(tm["name"])
            if "__" in tname or len(f"{args.slug}__{tname}") > 64:
                skipped.append(tname)
                continue
            eff = _guess_tool_effect(tname)
            suggested[tname] = eff.value
            ops_eff[tname] = eff

        docs = _synthesize_recipe_docs(args.slug, ops_eff, tools_meta=tools_meta)
        _print_json({
            "slug": args.slug,
            "tools": [tm["name"] for tm in tools_meta],
            "operations": suggested,
            "description": docs["description"],
            "usage_guide": docs["usage_guide"],
            "operation_hints": docs["operation_hints"],
            "examples": list(docs["examples"]),
            "skipped": skipped,
        })
        return int(ExitCode.OK)

    if sub == "sync":
        synced: list[dict[str, Any]] = []
        builtins_to_sync = [
            ("fs", ("-m", "agent_runtime.tools.file_mcp_server"), 15.0, 120.0),
            ("web", ("-m", "agent_runtime.tools.web_mcp_server"), 20.0, 45.0),
            ("shell", ("-m", "agent_runtime.tools.shell_mcp_server"), 15.0, 300.0),
        ]
        for b_slug, b_args, s_to, t_to in builtins_to_sync:
            res = _register_mcp_recipe(
                home=home,
                client=client,
                slug=b_slug,
                server_command=sys.executable,
                cmd_args=b_args,
                working_dir=WorkingDirKind.workspace,
                env_map={},
                startup_timeout=s_to,
                tool_timeout=t_to,
                discover=True,
                operations_str="",
            )
            synced.append(res)
        _print_json({"status": "synced", "recipes_file": str(recipes_file), "servers": synced})
        return int(ExitCode.OK)

    if sub == "add":
        if not getattr(args, "yes", False):
            cmd_preview = " ".join([args.server_command, *(args.cmd_args or ())])
            ans = input(f"Register MCP server '{args.slug}' ({cmd_preview})? [y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                print("Aborted.", file=sys.stderr)
                return int(ExitCode.ERROR)
        env_map = _parse_env_pairs(getattr(args, "env", None))
        wd_kind = WorkingDirKind(args.working_dir)
        startup_timeout = float(getattr(args, "startup_timeout", 15.0))
        tool_timeout = 120.0 if args.slug == "fs" else 270.0 if args.slug == "gmail" else 30.0
        res = _register_mcp_recipe(
            home=home,
            client=client,
            slug=args.slug,
            server_command=args.server_command,
            cmd_args=tuple(args.cmd_args or ()),
            working_dir=wd_kind,
            env_map=env_map,
            startup_timeout=startup_timeout,
            tool_timeout=tool_timeout,
            discover=bool(getattr(args, "discover", False)),
            operations_str=args.operations,
            version=args.version,
        )
        _print_json({"status": "added", **res})
        return int(ExitCode.OK)

    if sub == "remove":
        data = _load_or_init_recipes_dict(recipes_file)
        if args.slug not in data["recipes"]:
            print(f"Recipe '{args.slug}' not found.", file=sys.stderr)
            return int(ExitCode.ERROR)
        del data["recipes"][args.slug]
        recipes_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            client.reload_mcp()
        except DaemonUnavailableError:
            pass
        print(f"Removed MCP recipe '{args.slug}'.")
        return int(ExitCode.OK)

    if sub == "test":
        data = _load_or_init_recipes_dict(recipes_file)
        raw_rec = data["recipes"].get(args.slug)
        if not raw_rec:
            print(f"Recipe '{args.slug}' not found.", file=sys.stderr)
            return int(ExitCode.ERROR)
        recipe = McpRecipe.model_validate(raw_rec)
        exec_path, err_msg = safe_find_executable(recipe.command)
        if exec_path is None:
            print(f"ERROR: {err_msg}", file=sys.stderr)
            return int(ExitCode.ERROR)

        if recipe.content_hash is not None:
            actual_hash = compute_executable_sha256(exec_path)
            if actual_hash != recipe.content_hash.lower():
                print(
                    f"ERROR: Executable SHA-256 mismatch ({actual_hash} != {recipe.content_hash})",
                    file=sys.stderr,
                )
                return int(ExitCode.ERROR)

        import asyncio

        async def _probe(ws_dir: Path | None) -> list[str]:
            sess = McpSession(
                ResolvedRecipe(recipe=recipe, resolved_executable=exec_path),
                secret_store=KeyringSecretStore(),
                workspace_dir=ws_dir,
            )
            try:
                await sess.start()
                tools = await sess.list_tools()
                return [getattr(t, "name", str(t)) for t in tools]
            finally:
                await sess.close()

        if args.workspace:
            tool_names = asyncio.run(_probe(Path(args.workspace).resolve()))
        elif recipe.working_dir == WorkingDirKind.workspace:
            with tempfile.TemporaryDirectory(prefix="mcp_test_ws_") as tmp_ws:
                tool_names = asyncio.run(_probe(Path(tmp_ws).resolve()))
        else:
            tool_names = asyncio.run(_probe(None))

        _print_json({"slug": args.slug, "status": "ok", "tools": tool_names})
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _secrets_index_path(home: Path) -> Path:
    return home / "secrets_index.json"


def _load_secrets_index(home: Path) -> dict[str, list[str]]:
    p = _secrets_index_path(home)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_secrets_index(home: Path, index: dict[str, list[str]]) -> None:
    p = _secrets_index_path(home)
    p.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cmd_secrets(args: argparse.Namespace, client: ControlClient, home: Path) -> int:
    import keyring

    sub = args.secrets_cmd
    service = KeyringSecretStore.SERVICE_NAME

    if sub == "set":
        hosts = [h.strip().lower() for h in args.hosts.split(",") if h.strip()]
        if not hosts:
            print("ERROR: At least one allowed host must be specified via --hosts.", file=sys.stderr)
            return int(ExitCode.ERROR)

        if args.stdin:
            secret_val = sys.stdin.readline().rstrip("\r\n")
        else:
            secret_val = getpass.getpass(f"Enter secret value for '{args.credentials_ref}': ").strip()

        if not secret_val:
            print("ERROR: Secret value cannot be empty.", file=sys.stderr)
            return int(ExitCode.ERROR)

        payload = json.dumps({"secret": secret_val, "allowed_hosts": hosts}, ensure_ascii=False)
        keyring.set_password(service, args.credentials_ref, payload)

        idx = _load_secrets_index(home)
        idx[args.credentials_ref] = sorted(set(hosts))
        _save_secrets_index(home, idx)
        print(f"Secret '{args.credentials_ref}' stored in keyring for hosts: {idx[args.credentials_ref]}")

        try:
            client.reload_secrets(args.credentials_ref)
        except DaemonUnavailableError:
            pass
        return int(ExitCode.OK)

    if sub == "list":
        idx = _load_secrets_index(home)
        _print_json({"secrets": [{"credentials_ref": k, "allowed_hosts": v} for k, v in sorted(idx.items())]})
        return int(ExitCode.OK)

    if sub == "delete":
        try:
            keyring.delete_password(service, args.credentials_ref)
        except Exception:
            pass
        idx = _load_secrets_index(home)
        idx.pop(args.credentials_ref, None)
        _save_secrets_index(home, idx)
        try:
            client.reload_secrets(args.credentials_ref)
        except DaemonUnavailableError:
            pass
        print(f"Deleted secret '{args.credentials_ref}'.")
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _cmd_memory(args: argparse.Namespace, client: ControlClient) -> int:
    sub = args.memory_cmd
    if sub == "episodes":
        eps = client.list_episodes(workspace=args.workspace, limit=args.limit)
        _print_json({"episodes": eps})
        return int(ExitCode.OK)

    if sub == "skills":
        sks = client.list_skills(
            workspace=args.workspace,
            profile=args.profile,
            limit=args.limit,
        )
        _print_json({"skills": sks})
        return int(ExitCode.OK)

    if sub == "add-skill":
        rule_text = args.rule or ""
        if args.file:
            rule_text = Path(args.file).read_text(encoding="utf-8")
        if not rule_text.strip():
            print("ERROR: Provide skill content via --rule or --file.", file=sys.stderr)
            return int(ExitCode.ERROR)
        title = args.title or args.slug
        res = client.add_skill(
            args.slug,
            title,
            rule_text,
            workspace=args.workspace,
            profile=args.profile or "",
        )
        _print_json(res)
        return int(ExitCode.OK)

    if sub == "remove-skill":
        res = client.remove_skill(args.slug, workspace=args.workspace)
        _print_json(res)
        return int(ExitCode.OK)

    return int(ExitCode.ERROR)


def _cmd_clients(args: argparse.Namespace, client: ControlClient) -> int:
    sub = args.clients_cmd
    if sub == "list":
        _print_json({"clients": client.list_clients()})
        return int(ExitCode.OK)
    if sub == "add":
        res = client.add_client(args.client_name, overwrite=bool(args.overwrite))
        _print_json(res)
        return int(ExitCode.OK)
    if sub == "revoke":
        res = client.revoke_client(args.client_name, force=bool(args.force))
        _print_json(res)
        return int(ExitCode.OK)
    return int(ExitCode.ERROR)


def _cmd_ui(args: argparse.Namespace, home: Path) -> int:
    import shutil
    import subprocess
    import threading
    import webbrowser

    from agent_runtime.daemon.ui_server import UI_DIST_DIR, create_ui_app

    info = read_control_file(home)
    if info is None or not is_daemon_process_alive(info):
        print("Starting background daemon...")
        info = spawn_daemon_background(runtime_home=home)
        print(f"Daemon started on http://{info.host}:{info.port} (PID={info.pid})")

    port = int(args.port)
    url = f"http://127.0.0.1:{port}"
    use_dev = bool(getattr(args, "dev", False))

    if not use_dev and (UI_DIST_DIR / "index.html").is_file():
        import uvicorn

        def _open_browser_later() -> None:
            time.sleep(0.8)
            if not args.no_open:
                if sys.platform == "win32":
                    edge_exe = (
                        shutil.which("msedge.exe")
                        or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
                    )
                    if Path(edge_exe).is_file():
                        subprocess.Popen([edge_exe, f"--app={url}"])
                        return
                webbrowser.open(url)

        if not args.no_open:
            threading.Thread(target=_open_browser_later, daemon=True).start()

        print(f"Serving Agent Runtime Studio at {url} (bundled UI)...")
        app = create_ui_app(home)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
        return int(ExitCode.OK)

    repo_root = Path(__file__).resolve().parents[3]
    ui_dir = repo_root / "ui"
    if not (ui_dir / "package.json").is_file():
        print(f"ERROR: Bundled UI not found at '{UI_DIST_DIR}' and dev UI not found at '{ui_dir}'.", file=sys.stderr)
        return int(ExitCode.ERROR)

    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_cmd:
        print("ERROR: 'npm' was not found in PATH. Install Node.js to run the dev UI.", file=sys.stderr)
        return int(ExitCode.ERROR)

    env = dict(os.environ)
    env["AGENT_RUNTIME_HOME"] = str(home)

    print(f"Launching Agent Runtime Studio (dev mode) at {url} ...")
    vite_proc = subprocess.Popen(
        [npm_cmd, "run", "dev", "--", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ui_dir),
        env=env,
    )

    try:
        time.sleep(1.2)
        if not args.no_open:
            if sys.platform == "win32":
                edge_exe = (
                    shutil.which("msedge.exe")
                    or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
                )
                if Path(edge_exe).is_file():
                    subprocess.Popen([edge_exe, f"--app={url}"])
                else:
                    webbrowser.open(url)
            else:
                webbrowser.open(url)

        return vite_proc.wait()
    except KeyboardInterrupt:
        print("\nStopping UI server...")
        vite_proc.terminate()
        return int(ExitCode.OK)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentctl", description="Agent Runtime Control CLI")
    parser.add_argument("--runtime-home", default=None, help="Override runtime_home directory")
    parser.add_argument("--client", default="default", help="Client token profile name (default: 'default')")

    sub = parser.add_subparsers(dest="command", required=True)

    p_daemon = sub.add_parser("daemon", help="Manage daemon lifecycle")
    d_sub = p_daemon.add_subparsers(dest="daemon_cmd", required=True)
    d_start = d_sub.add_parser("start", help="Start daemon, restarting it first if already running")
    d_start.add_argument("--drain-timeout", type=float, default=2.0, help="Seconds to drain active runs before stopping an existing daemon")
    d_stop = d_sub.add_parser("stop")
    d_stop.add_argument("--drain-timeout", type=float, default=2.0)
    d_stop.add_argument("--force", action="store_true", help="Force kill daemon if graceful stop times out")
    d_sub.add_parser("status")
    d_sub.add_parser("run")
    d_logs = d_sub.add_parser("logs")
    d_logs.add_argument("--tail", type=int, default=100)

    p_run = sub.add_parser("run", help="Start a pipeline run on the daemon")
    p_run.add_argument("pipeline_file", help="Path to pipeline JSON specification")
    p_run.add_argument("--input", default=None, help="JSON string or path to input JSON file")
    p_run.add_argument("--workspace", default=None, help="Workspace directory for the run")
    p_run.add_argument("--schema-dir", default=None, help="Base directory for output schemas")
    p_run.add_argument("--run-id", default=None, help="Optional explicit run_id")
    p_run.add_argument("--pinned", action="store_true", help="Pin run payloads against retention purge")
    p_run.add_argument("--follow", action="store_true", help="Stream live events via SSE")
    p_run.add_argument("--wait", action="store_true", help="Wait for run completion and return status exit code")
    p_run.add_argument(
        "--interactive",
        action="store_true",
        help="Pause at output node for user review/feedback loop before finishing run",
    )

    p_runs = sub.add_parser("runs", help="Inspect and control runs")
    r_sub = p_runs.add_subparsers(dest="runs_cmd", required=True)
    r_app = r_sub.add_parser("approve", help="Approve or steer a pending tool call in waiting_for_approval")
    r_app.add_argument("run_id")
    r_app.add_argument("--node", default=None, help="Optional node_id")
    r_app.add_argument("--comment", default=None, help="Approval comment")
    r_app.add_argument("--feedback", default=None, help="Steering feedback or reply to ask_human")
    r_app.add_argument("--modified-args", default=None, help="JSON object overriding tool call arguments")
    r_app.add_argument("--follow", action="store_true")
    r_app.add_argument("--wait", action="store_true")
    r_app.add_argument("--iteration", type=int, default=None, help="Optional node iteration")
    r_app.add_argument("--finish", action="store_true", help="Approve and finish interactive review loop")
    r_app.add_argument("--targets", default=None, help="Comma-separated target node IDs to route feedback to")
    r_rej = r_sub.add_parser("reject", help="Reject a pending tool call in waiting_for_approval")
    r_rej.add_argument("run_id")
    r_rej.add_argument("--node", default=None, help="Optional node_id")
    r_rej.add_argument("--comment", default=None, help="Rejection reason")

    r_list = r_sub.add_parser("list")
    r_list.add_argument("--status", default=None)
    r_list.add_argument("--limit", type=int, default=100)

    r_insp = r_sub.add_parser("inspect")
    r_insp.add_argument("run_id")

    r_evs = r_sub.add_parser("events")
    r_evs.add_argument("run_id")
    r_evs.add_argument("--after", type=int, default=0)
    r_evs.add_argument("--limit", type=int, default=100)
    r_evs.add_argument("--follow", action="store_true")

    r_canc = r_sub.add_parser("cancel")
    r_canc.add_argument("run_id")

    r_res = r_sub.add_parser("resume")
    r_res.add_argument("run_id")
    r_res.add_argument("--follow", action="store_true")

    r_resolv = r_sub.add_parser("resolve")
    r_resolv.add_argument("run_id")
    r_resolv.add_argument("node_id")
    r_resolv.add_argument("action", choices=["retry", "skip", "completed"])
    r_resolv.add_argument("--comment", default=None)
    r_resolv.add_argument("--output", default=None, help="JSON output when action=completed")
    r_resolv.add_argument("--follow", action="store_true")

    p_pipe = sub.add_parser("pipeline", help="Offline pipeline utilities and bundle packaging")
    pp_sub = p_pipe.add_subparsers(dest="pipeline_cmd", required=True)
    p_val = pp_sub.add_parser("validate")
    p_val.add_argument("pipeline_file")
    p_val.add_argument("--schema-dir", default=None)

    p_exp = pp_sub.add_parser("export", help="Export pipeline, schemas, and skills into a portable .zip bundle")
    p_exp.add_argument("pipeline_file")
    p_exp.add_argument("-o", "--output", required=True, help="Output .zip file path")
    p_exp.add_argument("--schema-dir", default=None)
    p_exp.add_argument("--skills-dir", default=None)

    p_imp = pp_sub.add_parser("import", help="Validate and import a portable .zip bundle")
    p_imp.add_argument("bundle_file")
    p_imp.add_argument("--target-dir", default=None, help="Directory to extract bundle into")

    p_mcp = sub.add_parser("mcp", help="Manage local MCP server recipes")
    m_sub = p_mcp.add_subparsers(dest="mcp_cmd", required=True)
    m_sub.add_parser("list")
    m_sub.add_parser("sync", help="Auto-discover and register all built-in MCP servers (fs, web) with full normalized schemas & usage guides")

    m_probe = m_sub.add_parser("probe", help="Temporarily start an MCP server and discover its tools + normalized schema")
    m_probe.add_argument("slug")
    m_probe.add_argument("server_command", metavar="command")
    m_probe.add_argument("--working-dir", choices=["none", "workspace"], default="none")
    m_probe.add_argument("--env", action="append", default=[], help="ENV_VAR=credentials_ref")
    m_probe.add_argument("--startup-timeout", type=float, default=20.0)

    m_add = m_sub.add_parser("add")
    m_add.add_argument("slug")
    m_add.add_argument("server_command", metavar="command")
    m_add.add_argument("--operations", default="read:read", help="Comma-separated op:effect pairs")
    m_add.add_argument("--working-dir", choices=["none", "workspace"], default="none")
    m_add.add_argument("--version", default="1.0.0")
    m_add.add_argument("--env", action="append", default=[], help="ENV_VAR=credentials_ref")
    m_add.add_argument("--startup-timeout", type=float, default=15.0)
    m_add.add_argument("--discover", action="store_true", help="Auto-discover tools & generate full schema/guides from MCP server")
    m_add.add_argument("--yes", action="store_true", help="Skip interactive confirmation (no -y alias)")

    m_rem = m_sub.add_parser("remove")
    m_rem.add_argument("slug")

    m_test = m_sub.add_parser("test")
    m_test.add_argument("slug")
    m_test.add_argument("--workspace", default=None)

    p_sec = sub.add_parser("secrets", help="Manage credentials in OS keyring")
    s_sub = p_sec.add_subparsers(dest="secrets_cmd", required=True)
    s_set = s_sub.add_parser("set")
    s_set.add_argument("credentials_ref")
    s_set.add_argument("--hosts", required=True, help="Comma-separated allowed hosts")
    s_set.add_argument("--stdin", action="store_true", help="Read secret from stdin")
    s_sub.add_parser("list")
    s_del = s_sub.add_parser("delete")
    s_del.add_argument("credentials_ref")

    p_cli = sub.add_parser("clients", help="Manage Control API client tokens")
    c_sub = p_cli.add_subparsers(dest="clients_cmd", required=True)
    c_sub.add_parser("list")
    c_add = c_sub.add_parser("add")
    c_add.add_argument("client_name")
    c_add.add_argument("--overwrite", action="store_true")
    c_rev = c_sub.add_parser("revoke")
    c_rev.add_argument("client_name")
    c_rev.add_argument("--force", action="store_true", help="Force revoking 'default' client token")

    p_mem = sub.add_parser("memory", help="Manage Cached Context episodes and learned skills")
    mem_sub = p_mem.add_subparsers(dest="memory_cmd", required=True)

    m_eps = mem_sub.add_parser("episodes", help="List recorded project episodes (Cached Context)")
    m_eps.add_argument("--workspace", default=None)
    m_eps.add_argument("--limit", type=int, default=20)

    m_sks = mem_sub.add_parser("skills", help="List learned and configured skills")
    m_sks.add_argument("--workspace", default=None)
    m_sks.add_argument("--profile", default=None)
    m_sks.add_argument("--limit", type=int, default=50)

    m_add_sk = mem_sub.add_parser("add-skill", help="Add or update a reusable skill/rule")
    m_add_sk.add_argument("slug")
    m_add_sk.add_argument("--title", default=None, help="Short title of the skill")
    m_add_sk.add_argument("--rule", default=None, help="Rule text content")
    m_add_sk.add_argument("--file", default=None, help="Path to markdown file with skill content")
    m_add_sk.add_argument("--profile", default="", help="Optional agent profile filter")
    m_add_sk.add_argument("--workspace", default=None, help="Optional workspace scope")

    m_rem_sk = mem_sub.add_parser("remove-skill", help="Delete a learned skill")
    m_rem_sk.add_argument("slug")
    m_rem_sk.add_argument("--workspace", default=None)

    p_data = sub.add_parser("data", help="Export or purge local runtime data (Principle P1)")
    dt_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    dt_exp = dt_sub.add_parser("export", help="Export runtime.db and local data to a .zip archive")
    dt_exp.add_argument("output", help="Destination .zip path")
    dt_prg = dt_sub.add_parser("purge", help="Purge all runs, events, payloads, and memory from runtime_home")
    dt_prg.add_argument("--yes", action="store_true", help="Skip confirmation prompt")

    p_auth = sub.add_parser("auth", help="Manage platform device authentication (30-day device token)")
    au_sub = p_auth.add_subparsers(dest="auth_cmd", required=True)
    au_sub.add_parser("status", help="Show current device authentication state")

    au_login = au_sub.add_parser("login", help="Save a 30-day device access token from the platform")
    au_login.add_argument("--token", default=None, help="Device JWT token (if omitted, prompts securely)")
    au_login.add_argument("--backend-url", default=None, help="Platform backend base URL")
    au_login.add_argument("--bundle-id", type=int, default=None, help="Optional bound ConfigBundle ID")
    au_login.add_argument("--stdin", action="store_true", help="Read token from stdin")

    au_sub.add_parser("logout", help="Remove stored device token and clear auth state")

    p_ui = sub.add_parser("ui", help="Launch Agent Runtime Studio UI in a native app window")
    p_ui.add_argument("--port", type=int, default=5174, help="Local UI port (default: 5174)")
    p_ui.add_argument("--no-open", action="store_true", help="Do not open app window automatically")
    p_ui.add_argument("--dev", action="store_true", help="Run Vite dev server instead of bundled UI")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_console()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]

    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        cli_argv = raw_argv[:sep_idx]
        dash_args = raw_argv[sep_idx + 1 :]
    else:
        cli_argv = raw_argv
        dash_args = []

    parser = build_parser()
    args, unknown = parser.parse_known_args(cli_argv)

    if unknown:
        if args.command == "mcp" and getattr(args, "mcp_cmd", None) in ("add", "probe"):
            print(
                f"ERROR: Server arguments ({' '.join(unknown)}) must be separated with '--'. "
                f"Example: agentctl mcp {args.mcp_cmd} {args.slug} {args.server_command} -- {' '.join(unknown)}",
                file=sys.stderr,
            )
            return int(ExitCode.ERROR)
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")

    if args.command == "mcp" and getattr(args, "mcp_cmd", None) in ("add", "probe"):
        args.cmd_args = dash_args
    elif dash_args:
        parser.error(f"unrecognized arguments after '--': {' '.join(dash_args)}")

    home = resolve_runtime_home(args.runtime_home)

    if args.command == "pipeline":
        return _cmd_pipeline(args, home)

    if args.command == "data":
        return _cmd_data(args, home)

    if args.command == "auth":
        return _cmd_auth(args, home)

    if args.command == "ui":
        return _cmd_ui(args, home)

    client = ControlClient(runtime_home=home, client_name=args.client)

    if args.command == "secrets":
        return _cmd_secrets(args, client, home)

    try:
        if args.command == "daemon":
            return _cmd_daemon(args, client, home)
        if args.command == "run":
            return _cmd_run(args, client)
        if args.command == "runs":
            return _cmd_runs(args, client)
        if args.command == "mcp":
            return _cmd_mcp(args, client, home)
        if args.command == "clients":
            return _cmd_clients(args, client)
        if args.command == "memory":
            return _cmd_memory(args, client)
    except DaemonUnavailableError as exc:
        print(f"DAEMON UNAVAILABLE: {exc}", file=sys.stderr)
        return int(ExitCode.DAEMON_UNAVAILABLE)
    except ControlApiError as exc:
        print(f"API ERROR ({exc.status_code}): {exc}", file=sys.stderr)
        return int(ExitCode.ERROR)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return int(ExitCode.ERROR)

    return int(ExitCode.ERROR)
