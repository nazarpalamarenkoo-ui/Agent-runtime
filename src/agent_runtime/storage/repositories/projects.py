from __future__ import annotations

import json
import sqlite3
from typing import Any
import uuid


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def list_projects(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT p.project_id, p.name, p.workspace_path, p.description, p.created_at, p.updated_at,
               (SELECT COUNT(*) FROM workflows w WHERE w.project_id = p.project_id) AS wf_count,
               (SELECT COUNT(*) FROM chat_threads c WHERE c.project_id = p.project_id) AS chat_count
        FROM projects p
        ORDER BY p.updated_at DESC
        """
    ).fetchall()
    return [
        {
            "project_id": str(r[0]),
            "name": str(r[1]),
            "workspace_path": str(r[2]),
            "description": str(r[3] or ""),
            "created_at": str(r[4]),
            "updated_at": str(r[5]),
            "workflow_count": int(r[6]),
            "chat_count": int(r[7]),
        }
        for r in rows
    ]


def get_project(conn: sqlite3.Connection, project_id: str) -> dict[str, Any] | None:
    r = conn.execute(
        """
        SELECT project_id, name, workspace_path, description, created_at, updated_at
        FROM projects WHERE project_id = ?
        """,
        (project_id,),
    ).fetchone()
    if r is None:
        return None
    return {
        "project_id": str(r[0]),
        "name": str(r[1]),
        "workspace_path": str(r[2]),
        "description": str(r[3] or ""),
        "created_at": str(r[4]),
        "updated_at": str(r[5]),
    }


def create_project(
    conn: sqlite3.Connection,
    *,
    name: str,
    workspace_path: str,
    now_iso: str,
    description: str = "",
    project_id: str | None = None,
) -> dict[str, Any]:
    pid = project_id or _new_id("proj")
    conn.execute(
        """
        INSERT INTO projects (project_id, name, workspace_path, description, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (pid, name.strip() or "Untitled Project", workspace_path.strip(), description.strip(), now_iso, now_iso),
    )
    return {
        "project_id": pid,
        "name": name.strip() or "Untitled Project",
        "workspace_path": workspace_path.strip(),
        "description": description.strip(),
        "created_at": now_iso,
        "updated_at": now_iso,
        "workflow_count": 0,
        "chat_count": 0,
    }


def update_project(
    conn: sqlite3.Connection,
    project_id: str,
    *,
    name: str | None = None,
    workspace_path: str | None = None,
    description: str | None = None,
    now_iso: str,
) -> dict[str, Any] | None:
    cur = get_project(conn, project_id)
    if cur is None:
        return None
    new_name = name.strip() if isinstance(name, str) and name.strip() else cur["name"]
    new_ws = workspace_path.strip() if isinstance(workspace_path, str) else cur["workspace_path"]
    new_desc = description.strip() if isinstance(description, str) else cur["description"]
    conn.execute(
        "UPDATE projects SET name = ?, workspace_path = ?, description = ?, updated_at = ? WHERE project_id = ?",
        (new_name, new_ws, new_desc, now_iso, project_id),
    )
    return {**cur, "name": new_name, "workspace_path": new_ws, "description": new_desc, "updated_at": now_iso}


def delete_project(conn: sqlite3.Connection, project_id: str) -> bool:
    cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
    return cur.rowcount > 0


def list_workflows(conn: sqlite3.Connection, project_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT workflow_id, project_id, name, task_prompt, nodes_json, edges_json, created_at, updated_at
        FROM workflows
        WHERE project_id = ?
        ORDER BY created_at ASC
        """,
        (project_id,),
    ).fetchall()
    return [
        {
            "workflow_id": str(r[0]),
            "project_id": str(r[1]),
            "name": str(r[2]),
            "task_prompt": str(r[3] or ""),
            "nodes": json.loads(r[4]),
            "edges": json.loads(r[5]),
            "created_at": str(r[6]),
            "updated_at": str(r[7]),
        }
        for r in rows
    ]


def get_workflow(conn: sqlite3.Connection, workflow_id: str) -> dict[str, Any] | None:
    r = conn.execute(
        """
        SELECT workflow_id, project_id, name, task_prompt, nodes_json, edges_json, created_at, updated_at
        FROM workflows WHERE workflow_id = ?
        """,
        (workflow_id,),
    ).fetchone()
    if r is None:
        return None
    return {
        "workflow_id": str(r[0]),
        "project_id": str(r[1]),
        "name": str(r[2]),
        "task_prompt": str(r[3] or ""),
        "nodes": json.loads(r[4]),
        "edges": json.loads(r[5]),
        "created_at": str(r[6]),
        "updated_at": str(r[7]),
    }


def create_workflow(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    name: str,
    nodes: list[Any],
    edges: list[Any],
    now_iso: str,
    task_prompt: str = "",
    workflow_id: str | None = None,
) -> dict[str, Any]:
    wid = workflow_id or _new_id("wf")
    conn.execute(
        """
        INSERT INTO workflows (workflow_id, project_id, name, task_prompt, nodes_json, edges_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            wid,
            project_id,
            name.strip() or "Main Pipeline",
            task_prompt,
            json.dumps(nodes, ensure_ascii=False),
            json.dumps(edges, ensure_ascii=False),
            now_iso,
            now_iso,
        ),
    )
    conn.execute("UPDATE projects SET updated_at = ? WHERE project_id = ?", (now_iso, project_id))
    return {
        "workflow_id": wid,
        "project_id": project_id,
        "name": name.strip() or "Main Pipeline",
        "task_prompt": task_prompt,
        "nodes": nodes,
        "edges": edges,
        "created_at": now_iso,
        "updated_at": now_iso,
    }


def update_workflow(
    conn: sqlite3.Connection,
    workflow_id: str,
    *,
    name: str | None = None,
    task_prompt: str | None = None,
    nodes: list[Any] | None = None,
    edges: list[Any] | None = None,
    now_iso: str,
) -> dict[str, Any] | None:
    cur = get_workflow(conn, workflow_id)
    if cur is None:
        return None
    new_name = name.strip() if isinstance(name, str) and name.strip() else cur["name"]
    new_prompt = task_prompt if isinstance(task_prompt, str) else cur["task_prompt"]
    new_nodes = nodes if isinstance(nodes, list) else cur["nodes"]
    new_edges = edges if isinstance(edges, list) else cur["edges"]
    conn.execute(
        """
        UPDATE workflows
        SET name = ?, task_prompt = ?, nodes_json = ?, edges_json = ?, updated_at = ?
        WHERE workflow_id = ?
        """,
        (
            new_name,
            new_prompt,
            json.dumps(new_nodes, ensure_ascii=False),
            json.dumps(new_edges, ensure_ascii=False),
            now_iso,
            workflow_id,
        ),
    )
    return {
        **cur,
        "name": new_name,
        "task_prompt": new_prompt,
        "nodes": new_nodes,
        "edges": new_edges,
        "updated_at": now_iso,
    }


def delete_workflow(conn: sqlite3.Connection, workflow_id: str) -> bool:
    cur = conn.execute("DELETE FROM workflows WHERE workflow_id = ?", (workflow_id,))
    return cur.rowcount > 0

def list_chat_threads(conn: sqlite3.Connection, project_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT thread_id, project_id, title, mode, workflow_id, provider, model,
               credentials_ref, tools_json, approval_mode, system_prompt, created_at, updated_at
        FROM chat_threads
        WHERE project_id = ?
        ORDER BY updated_at DESC
        """,
        (project_id,),
    ).fetchall()
    return [
        {
            "thread_id": str(r[0]),
            "project_id": str(r[1]),
            "title": str(r[2]),
            "mode": str(r[3]),
            "workflow_id": str(r[4]) if r[4] else None,
            "provider": str(r[5]),
            "model": str(r[6]),
            "credentials_ref": str(r[7]) if r[7] else None,
            "tools": json.loads(r[8] or "[]"),
            "approval_mode": str(r[9]),
            "system_prompt": str(r[10] or ""),
            "created_at": str(r[11]),
            "updated_at": str(r[12]),
        }
        for r in rows
    ]


def get_chat_thread(conn: sqlite3.Connection, thread_id: str) -> dict[str, Any] | None:
    r = conn.execute(
        """
        SELECT thread_id, project_id, title, mode, workflow_id, provider, model,
               credentials_ref, tools_json, approval_mode, system_prompt, created_at, updated_at
        FROM chat_threads WHERE thread_id = ?
        """,
        (thread_id,),
    ).fetchone()
    if r is None:
        return None
    return {
        "thread_id": str(r[0]),
        "project_id": str(r[1]),
        "title": str(r[2]),
        "mode": str(r[3]),
        "workflow_id": str(r[4]) if r[4] else None,
        "provider": str(r[5]),
        "model": str(r[6]),
        "credentials_ref": str(r[7]) if r[7] else None,
        "tools": json.loads(r[8] or "[]"),
        "approval_mode": str(r[9]),
        "system_prompt": str(r[10] or ""),
        "created_at": str(r[11]),
        "updated_at": str(r[12]),
    }


def create_chat_thread(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    title: str,
    now_iso: str,
    mode: str = "agent",
    workflow_id: str | None = None,
    provider: str = "groq",
    model: str = "qwen/qwen3.8-27b",
    credentials_ref: str | None = None,
    tools: list[str] | None = None,
    approval_mode: str = "autonomous",
    system_prompt: str = "",
) -> dict[str, Any]:
    tid = _new_id("chat")
    eff_tools = tools if tools is not None else ["fs", "shell"]
    conn.execute(
        """
        INSERT INTO chat_threads (
            thread_id, project_id, title, mode, workflow_id, provider, model,
            credentials_ref, tools_json, approval_mode, system_prompt, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            tid,
            project_id,
            title.strip() or "New Chat",
            mode,
            workflow_id,
            provider,
            model,
            credentials_ref,
            json.dumps(eff_tools, ensure_ascii=False),
            approval_mode,
            system_prompt,
            now_iso,
            now_iso,
        ),
    )
    return {
        "thread_id": tid,
        "project_id": project_id,
        "title": title.strip() or "New Chat",
        "mode": mode,
        "workflow_id": workflow_id,
        "provider": provider,
        "model": model,
        "credentials_ref": credentials_ref,
        "tools": eff_tools,
        "approval_mode": approval_mode,
        "system_prompt": system_prompt,
        "created_at": now_iso,
        "updated_at": now_iso,
    }


def update_chat_thread(
    conn: sqlite3.Connection,
    thread_id: str,
    patch: dict[str, Any],
    *,
    now_iso: str,
) -> dict[str, Any] | None:
    cur = get_chat_thread(conn, thread_id)
    if cur is None:
        return None
    merged = {
        "title": str(patch.get("title") or cur["title"]).strip() or cur["title"],
        "mode": str(patch.get("mode") or cur["mode"]),
        "workflow_id": patch["workflow_id"] if "workflow_id" in patch else cur["workflow_id"],
        "provider": str(patch.get("provider") or cur["provider"]),
        "model": str(patch.get("model") or cur["model"]),
        "credentials_ref": (
            patch["credentials_ref"] if "credentials_ref" in patch else cur["credentials_ref"]
        ),
        "tools": patch["tools"] if isinstance(patch.get("tools"), list) else cur["tools"],
        "approval_mode": str(patch.get("approval_mode") or cur["approval_mode"]),
        "system_prompt": (
            str(patch["system_prompt"]) if "system_prompt" in patch else cur["system_prompt"]
        ),
    }
    conn.execute(
        """
        UPDATE chat_threads
        SET title = ?, mode = ?, workflow_id = ?, provider = ?, model = ?,
            credentials_ref = ?, tools_json = ?, approval_mode = ?, system_prompt = ?, updated_at = ?
        WHERE thread_id = ?
        """,
        (
            merged["title"],
            merged["mode"],
            merged["workflow_id"],
            merged["provider"],
            merged["model"],
            merged["credentials_ref"],
            json.dumps(merged["tools"], ensure_ascii=False),
            merged["approval_mode"],
            merged["system_prompt"],
            now_iso,
            thread_id,
        ),
    )
    return {**cur, **merged, "updated_at": now_iso}


def delete_chat_thread(conn: sqlite3.Connection, thread_id: str) -> bool:
    cur = conn.execute("DELETE FROM chat_threads WHERE thread_id = ?", (thread_id,))
    return cur.rowcount > 0


def list_chat_messages(
    conn: sqlite3.Connection,
    thread_id: str,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT message_id, thread_id, role, content, tool_trace_json, run_id, created_at
        FROM chat_messages
        WHERE thread_id = ?
        ORDER BY created_at ASC
        LIMIT ?
        """,
        (thread_id, limit),
    ).fetchall()
    return [
        {
            "message_id": str(r[0]),
            "thread_id": str(r[1]),
            "role": str(r[2]),
            "content": str(r[3]),
            "tool_trace": json.loads(r[4]) if r[4] else [],
            "run_id": str(r[5]) if r[5] else None,
            "created_at": str(r[6]),
        }
        for r in rows
    ]


def append_chat_message(
    conn: sqlite3.Connection,
    *,
    thread_id: str,
    role: str,
    content: str,
    now_iso: str,
    tool_trace: list[dict[str, Any]] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    mid = _new_id("msg")
    trace_json = json.dumps(tool_trace, ensure_ascii=False) if tool_trace else None
    conn.execute(
        """
        INSERT INTO chat_messages (message_id, thread_id, role, content, tool_trace_json, run_id, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (mid, thread_id, role, content, trace_json, run_id, now_iso),
    )
    conn.execute("UPDATE chat_threads SET updated_at = ? WHERE thread_id = ?", (now_iso, thread_id))
    return {
        "message_id": mid,
        "thread_id": thread_id,
        "role": role,
        "content": content,
        "tool_trace": tool_trace or [],
        "run_id": run_id,
        "created_at": now_iso,
    }
