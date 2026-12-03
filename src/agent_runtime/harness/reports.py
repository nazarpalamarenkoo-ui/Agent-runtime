from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from agent_runtime.contracts.events import EventType
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events as events_repo


async def write_node_execution_report(
    *,
    storage: Storage,
    workspace_dir: Path | None,
    key: NodeKey,
    attempt: int,
    status: str,
    result_output: Any = None,
    error_message: str | None = None,
) -> Path | None:
    """Writes a markdown execution report to <workspace>/.agent_memory/reports/."""
    if workspace_dir is None or not workspace_dir.is_dir():
        return None

    def _collect(conn: sqlite3.Connection) -> dict[str, Any]:
        evs = events_repo.events_after(conn, key.run_id, after_seq=0, limit=10000)
        node_evs = [
            e for e in evs
            if e.node_id == key.node_id and e.iteration == key.iteration and e.attempt == attempt
        ]
        thoughts: list[str] = []
        actions: list[str] = []
        failures: list[str] = []
        models: list[str] = []

        for e in node_evs:
            data = e.data if isinstance(e.data, Mapping) else {}
            if e.type == EventType.llm_completed:
                m_name = data.get("model")
                if isinstance(m_name, str) and m_name not in models:
                    models.append(m_name)
                th = data.get("thought")
                if isinstance(th, str) and th.strip():
                    thoughts.append(th.strip())
            elif e.type == EventType.tool_intent:
                actions.append(f"- INTENT `{data.get('tool')}.{data.get('operation')}`")
            elif e.type == EventType.tool_result:
                actions.append(f"- OK call `{data.get('call_id')}` (payload={e.payload_id})")
            elif e.type == EventType.tool_failed:
                err_obj = data.get("error") if isinstance(data.get("error"), Mapping) else {}
                failures.append(f"- TOOL FAILED: {err_obj.get('message') or data}")
            elif e.type == EventType.policy_denied:
                failures.append(f"- POLICY DENIED ({data.get('tool')}.{data.get('operation')}): {data.get('reason')}")
            elif e.type == EventType.llm_failed:
                failures.append(f"- LLM FAILED: {data.get('error')}")

        return {
            "thoughts": thoughts[-12:],
            "actions": actions[-20:],
            "failures": failures[-10:],
            "models": models,
        }

    trace = await storage.read(_collect)

    reports_dir = workspace_dir / ".agent_memory" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{key.node_id}_iter{key.iteration}.md"

    created_files: list[str] = []
    summary_text = ""
    if isinstance(result_output, Mapping):
        summary_text = str(result_output.get("summary") or "")
        raw_cf = result_output.get("created_files")
        if isinstance(raw_cf, list):
            created_files = [str(x) for x in raw_cf if isinstance(x, str)]

    lines = [
        f"# Agent Report: `{key.node_id}` (iter={key.iteration}, attempt={attempt})",
        f"- **Status:** `{status}`",
        f"- **Model(s):** {', '.join(trace['models']) or 'unknown'}",
        "",
        "## What Was Done",
        summary_text or "(no summary returned)",
    ]
    if created_files:
        lines.append("- **Created/Updated Files:** " + ", ".join(f"`{f}`" for f in created_files))

    lines.append("")
    lines.append("## Agent Thoughts & Steps")
    if trace["thoughts"]:
        for idx, th in enumerate(trace["thoughts"], start=1):
            lines.append(f"{idx}. {th}")
    else:
        lines.append("- (no thoughts recorded)")

    if trace["actions"]:
        lines.append("")
        lines.append("## Tool Calls Log")
        lines.extend(trace["actions"])

    lines.append("")
    lines.append("## What Was NOT Done / Errors / Missing Capabilities")
    has_issues = False
    if error_message:
        lines.append(f"- **Execution Error:** {error_message}")
        has_issues = True
    if trace["failures"]:
        lines.extend(trace["failures"])
        has_issues = True
    if not has_issues:
        lines.append("- None")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def sync_project_status_checklist(workspace_dir: Path | None, candidate_files: Sequence[str] = ()) -> bool:
    """Marks completed files in PROJECT_STATUS.md when they exist and are non-empty on disk."""
    if workspace_dir is None or not workspace_dir.is_dir():
        return False
    status_file = workspace_dir / "PROJECT_STATUS.md"
    if not status_file.is_file():
        return False

    ws_root = workspace_dir.resolve()
    raw_lines = status_file.read_text(encoding="utf-8", errors="replace").splitlines()
    changed = False
    new_lines: list[str] = []

    verified_existing: set[str] = set()
    for f in candidate_files:
        p = (ws_root / f).resolve()
        if p.is_relative_to(ws_root) and p.is_file() and p.stat().st_size > 0:
            verified_existing.add(p.relative_to(ws_root).as_posix())

    path_in_line_re = re.compile(r"`?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]{1,8})`?")
    unchecked_re = re.compile(r"^(\s*[-*]\s+)\[\s\](\s+.*)$")

    for line in raw_lines:
        m = unchecked_re.match(line)
        if m:
            found_paths = path_in_line_re.findall(line)
            if any(
                (fp in verified_existing)
                or ((ws_root / fp).resolve().is_relative_to(ws_root) and (ws_root / fp).is_file() and (ws_root / fp).stat().st_size > 0)
                for fp in found_paths
            ):
                line = f"{m.group(1)}[x]{m.group(2)}"
                changed = True
        new_lines.append(line)

    if changed:
        status_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return changed


def load_recent_reports_summary(workspace_dir: Path | None, max_chars: int = 4000) -> str:
    """Loads recent agent markdown execution reports for planning context."""
    if workspace_dir is None or not workspace_dir.is_dir():
        return ""
    reports_dir = workspace_dir / ".agent_memory" / "reports"
    if not reports_dir.is_dir():
        return ""

    files = sorted(reports_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    chunks: list[str] = []
    total = 0
    for fp in files[:10]:
        try:
            txt = fp.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not txt:
            continue
        snippet = txt[:900]
        if total + len(snippet) > max_chars:
            break
        chunks.append(snippet)
        total += len(snippet)
    return "\n\n---\n\n".join(chunks)