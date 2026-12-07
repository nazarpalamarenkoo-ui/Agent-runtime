import ast
from collections.abc import Mapping
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any
import uuid

from agent_runtime.common.redaction import redact_sensitive_text
from agent_runtime.context.contracts import EvidenceItem
from agent_runtime.contracts.base import SpecId, StrictInt, StrictModel, UtcDatetime

MAX_SKILL_CONTENT_CHARS = 1200
MAX_EPISODE_SUMMARY_CHARS = 1000
MAX_SYMBOL_MAP_CHARS = 14000

_IGNORED_WS_DIRS = frozenset({
    ".git", ".agent_memory", "node_modules", ".venv", "venv", "env",
    "__pycache__", ".pytest_cache", "dist", "build", ".next",
})

_SQL_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_.\"`]+)\s*\((.*?)\);",
    flags=re.IGNORECASE | re.DOTALL,
)


class ProjectEpisodeRecord(StrictModel):
    episode_id: str
    run_id: str
    pipeline_id: str
    workspace: str
    task_summary: str
    outcome_summary: str
    created_at: UtcDatetime
    outcome_status: str = "succeeded"
    artifacts: tuple[str, ...] = ()


class LearnedSkillRecord(StrictModel):
    skill_id: str
    slug: SpecId
    workspace: str = ""
    profile: str = ""
    title: str
    content: str
    source_run_id: str | None = None
    utility_score: StrictInt = 1
    created_at: UtcDatetime
    updated_at: UtcDatetime


def normalize_workspace_key(workspace: Path | str | None) -> str:
    if not workspace:
        return ""
    return str(Path(workspace).resolve()).lower()


def insert_episode(conn: sqlite3.Connection, record: ProjectEpisodeRecord) -> None:
    ws_key = normalize_workspace_key(record.workspace)
    safe_task = str(redact_sensitive_text(record.task_summary))[:MAX_EPISODE_SUMMARY_CHARS]
    safe_outcome = str(redact_sensitive_text(record.outcome_summary))[:MAX_EPISODE_SUMMARY_CHARS]
    conn.execute(
        """
        INSERT INTO project_episodes (
            episode_id, run_id, pipeline_id, workspace, task_summary, outcome_summary, artifacts_json, created_at,
            outcome_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(episode_id) DO NOTHING;
        """,
        (
            record.episode_id,
            record.run_id,
            record.pipeline_id,
            ws_key,
            safe_task,
            safe_outcome,
            json.dumps(list(record.artifacts), ensure_ascii=False),
            record.created_at.isoformat(),
            record.outcome_status,
        ),
    )


def list_episodes(
    conn: sqlite3.Connection,
    workspace: Path | str | None = None,
    limit: int = 5,
) -> list[ProjectEpisodeRecord]:
    if workspace is not None and str(workspace).strip():
        ws_key = normalize_workspace_key(workspace)
        cursor = conn.execute(
            """
            SELECT episode_id, run_id, pipeline_id, workspace, task_summary, outcome_summary, artifacts_json, created_at, outcome_status
            FROM project_episodes
            WHERE workspace = ?
            ORDER BY created_at DESC
            LIMIT ?;
            """,
            (ws_key, limit),
        )
    else:
        cursor = conn.execute(
            """
            SELECT episode_id, run_id, pipeline_id, workspace, task_summary, outcome_summary, artifacts_json, created_at, outcome_status
            FROM project_episodes
            ORDER BY created_at DESC
            LIMIT ?;
            """,
            (limit,),
        )

    return [
        ProjectEpisodeRecord(
            episode_id=r[0],
            run_id=r[1],
            pipeline_id=r[2],
            workspace=r[3],
            task_summary=r[4],
            outcome_summary=r[5],
            artifacts=tuple(json.loads(r[6]) if r[6] else []),
            created_at=r[7],
            outcome_status=r[8],
        )
        for r in cursor.fetchall()
    ]


def select_relevant_episodes(
    episodes: list[ProjectEpisodeRecord],
    task_text: str,
    *,
    limit: int = 3,
) -> list[ProjectEpisodeRecord]:
    """Prefer episodes sharing concrete task terms, with recency as a tie-breaker."""
    terms = {
        token.lower()
        for token in re.findall(r"[a-zA-Z0-9_а-яА-ЯіїєґІЇЄҐ]{3,}", task_text, flags=re.UNICODE)
    }
    if not terms:
        return episodes[:limit]

    scored: list[tuple[int, int, ProjectEpisodeRecord]] = []
    for index, episode in enumerate(episodes):
        episode_terms = {
            token.lower()
            for token in re.findall(
                r"[a-zA-Z0-9_а-яА-ЯіїєґІЇЄҐ]{3,}",
                f"{episode.task_summary} {episode.outcome_summary} {' '.join(episode.artifacts)}",
                flags=re.UNICODE,
            )
        }
        overlap = len(terms & episode_terms)
        if overlap:
            scored.append((overlap, -index, episode))

    if not scored:
        return []
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [episode for _, _, episode in scored[:limit]]


def write_repeated_task_hook_proposals(
    workspace: Path | str,
    episodes: list[ProjectEpisodeRecord],
    *,
    now: datetime,
    minimum_repeats: int = 3,
) -> Path | None:
    """Write review-only task-hook proposals for repeated successful tasks."""
    ws_root = Path(workspace).resolve()
    if not ws_root.is_dir():
        return None

    stop_words = {
        "the", "and", "for", "with", "from", "that", "this", "into", "then", "create", "make", "build",
        "implement", "update", "fix", "project", "please", "task", "app", "code", "using", "use",
        "щоб", "для", "цей", "ця", "також", "зроби", "створи", "додай", "реалізуй", "проєкт", "проект",
    }
    groups: dict[str, list[ProjectEpisodeRecord]] = {}
    task_tokens: dict[str, tuple[str, ...]] = {}
    for episode in episodes:
        if episode.outcome_status != "succeeded":
            continue
        try:
            raw_task = json.loads(episode.task_summary)
        except Exception:
            raw_task = episode.task_summary
        if isinstance(raw_task, Mapping):
            task_text = " ".join(str(raw_task.get(key, "")) for key in ("task", "prompt", "initial_task", "user_prompt"))
            if not task_text.strip():
                task_text = json.dumps(raw_task, ensure_ascii=False)
        else:
            task_text = str(raw_task)
        tokens = tuple(sorted({
            token.lower()
            for token in re.findall(r"[\w.-]{4,}", task_text, flags=re.UNICODE)
            if token.lower() not in stop_words and not token.isdigit()
        }))
        if len(tokens) < 2:
            continue
        fingerprint = hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:12]
        groups.setdefault(fingerprint, []).append(episode)
        task_tokens[fingerprint] = tokens

    proposals_path = ws_root / ".agent_memory" / "hook_proposals.json"
    existing: dict[str, dict[str, Any]] = {}
    if proposals_path.is_file():
        try:
            parsed = json.loads(proposals_path.read_text(encoding="utf-8"))
            for item in parsed.get("proposals", []):
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    existing[item["id"]] = item
        except Exception:
            existing = {}

    for fingerprint, repeats in groups.items():
        if len(repeats) < minimum_repeats:
            continue
        common_artifacts = set(repeats[0].artifacts)
        for episode in repeats[1:]:
            common_artifacts.intersection_update(episode.artifacts)
        artifact_paths = sorted(common_artifacts)[:12]
        artifact_note = (
            "Shared successful output paths: " + ", ".join(f"`{path}`" for path in artifact_paths) + ". "
            if artifact_paths else ""
        )
        proposal_id = f"repeat_task_{fingerprint}"
        previous = existing.get(proposal_id, {})
        proposal = {
            "id": proposal_id,
            "status": previous.get("status", "proposed"),
            "title": f"Recurring workflow ({len(repeats)} successful runs)",
            "match_all": list(task_tokens[fingerprint][:5]),
            "match_any": [],
            "instructions": (
                f"This task pattern has completed successfully {len(repeats)} times in this workspace. "
                f"{artifact_note}Inspect these existing outputs first, reuse the established project conventions, "
                "and only create or modify files required by the current request."
            )[:1800],
            "evidence": {
                "successful_runs": len(repeats),
                "run_ids": [episode.run_id for episode in repeats[:10]],
                "common_artifacts": artifact_paths,
                "recent_outcomes": [episode.outcome_summary[:400] for episode in repeats[:3]],
            },
        }
        proposal.update({k: v for k, v in previous.items() if k not in proposal})
        existing[proposal_id] = proposal

    if not existing:
        return None
    memory_dir = proposals_path.parent
    if memory_dir.is_symlink():
        return None
    memory_dir.mkdir(parents=True, exist_ok=True)
    if not memory_dir.resolve().is_relative_to(ws_root):
        return None
    payload = {
        "schema_version": 1,
        "generated_at": now.isoformat(),
        "proposals": sorted(existing.values(), key=lambda item: str(item.get("id", "")))[:50],
    }
    temp_path = memory_dir / f".hook_proposals.{uuid.uuid4().hex}.tmp"
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(proposals_path)
    return proposals_path


def upsert_skill(
    conn: sqlite3.Connection,
    *,
    skill_id: str,
    slug: str,
    title: str,
    content: str,
    now: datetime,
    workspace: Path | str | None = None,
    profile: str = "",
    source_run_id: str | None = None,
) -> LearnedSkillRecord:
    ws_key = normalize_workspace_key(workspace)
    safe_title = str(redact_sensitive_text(title.strip()))[:160]
    safe_content = str(redact_sensitive_text(content.strip()))[:MAX_SKILL_CONTENT_CHARS]
    now_iso = now.isoformat()

    conn.execute(
        """
        INSERT INTO learned_skills (
            skill_id, slug, workspace, profile, title, content, source_run_id, utility_score, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
        ON CONFLICT(slug, workspace, profile) DO UPDATE SET
            title = excluded.title,
            content = excluded.content,
            utility_score = learned_skills.utility_score + 1,
            updated_at = excluded.updated_at;
        """,
        (
            skill_id,
            slug,
            ws_key,
            profile.strip(),
            safe_title,
            safe_content,
            source_run_id,
            now_iso,
            now_iso,
        ),
    )

    cursor = conn.execute(
        """
        SELECT skill_id, slug, workspace, profile, title, content, source_run_id, utility_score, created_at, updated_at
        FROM learned_skills
        WHERE slug = ? AND workspace = ? AND profile = ?;
        """,
        (slug, ws_key, profile.strip()),
    )
    row = cursor.fetchone()
    return LearnedSkillRecord(
        skill_id=row[0],
        slug=SpecId(row[1]),
        workspace=row[2],
        profile=row[3],
        title=row[4],
        content=row[5],
        source_run_id=row[6],
        utility_score=row[7],
        created_at=row[8],
        updated_at=row[9],
    )


def list_skills(
    conn: sqlite3.Connection,
    *,
    workspace: Path | str | None = None,
    profile: str | None = None,
    slugs: tuple[str, ...] = (),
    limit: int = 20,
) -> list[LearnedSkillRecord]:
    ws_key = normalize_workspace_key(workspace) if workspace else ""
    clauses = ["(workspace = '' OR workspace = ?)"] if ws_key else ["workspace = ''"]
    params: list[Any] = [ws_key] if ws_key else []
    if profile is not None:
        clauses.append("(profile = '' OR profile = ?)")
        params.append(profile)
    if slugs:
        placeholders = ",".join("?" for _ in slugs)
        order = f"CASE WHEN slug IN ({placeholders}) THEN 0 ELSE 1 END, utility_score DESC, updated_at DESC"
        params.extend(slugs)
    else:
        order = "utility_score DESC, updated_at DESC"
    query_limit = max(limit, 0) + len(slugs)
    params.append(query_limit)
    cursor = conn.execute(
        "SELECT skill_id, slug, workspace, profile, title, content, source_run_id, utility_score, created_at, updated_at "
        f"FROM learned_skills WHERE {' AND '.join(clauses)} ORDER BY {order} LIMIT ?;",
        params,
    )
    return [
        LearnedSkillRecord(
            skill_id=r[0], slug=SpecId(r[1]), workspace=r[2], profile=r[3], title=r[4], content=r[5],
            source_run_id=r[6], utility_score=r[7], created_at=r[8], updated_at=r[9],
        )
        for r in cursor.fetchall()
    ]


def delete_skill(
    conn: sqlite3.Connection,
    slug: str,
    workspace: Path | str | None = None,
    profile: str | None = None,
) -> bool:
    clauses = ["slug = ?"]
    params: list[Any] = [slug]
    if workspace is not None and str(workspace).strip():
        clauses.append("workspace = ?")
        params.append(normalize_workspace_key(workspace))
    if profile is not None:
        clauses.append("profile = ?")
        params.append(profile)
    cursor = conn.execute(f"DELETE FROM learned_skills WHERE {' AND '.join(clauses)};", params)
    return cursor.rowcount > 0


def _unparse_safe(node: ast.AST | None, max_len: int = 40) -> str:
    if node is None:
        return ""
    try:
        txt = ast.unparse(node)
        return txt if len(txt) <= max_len else (txt[: max_len - 3] + "...")
    except Exception:
        return ""


def _format_fn_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    parts: list[str] = []
    for a in node.args.args:
        if a.arg == "self":
            continue
        ann = _unparse_safe(a.annotation, 24)
        parts.append(f"{a.arg}: {ann}" if ann else a.arg)
    ret = _unparse_safe(node.returns, 28)
    ret_str = f" -> {ret}" if ret else ""
    route_hint = ""
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
            if dec.func.attr in ("get", "post", "put", "patch", "delete", "websocket") and dec.args:
                first_arg = dec.args[0]
                if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                    route_hint = f"@{dec.func.attr.upper()}('{first_arg.value}') "
    return f"{route_hint}{prefix}def {node.name}({', '.join(parts[:6])}){ret_str}"


def _extract_python_symbols(file_path: Path) -> list[str]:
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8", errors="replace"), filename=str(file_path))
    except Exception:
        return []

    items: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            fields: list[str] = []
            methods: list[str] = []
            for sub in node.body:
                if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    ann = _unparse_safe(sub.annotation, 20)
                    fields.append(f"{sub.target.id}: {ann}" if ann else sub.target.id)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and not t.id.startswith("_"):
                            fields.append(t.id)
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub.name.startswith("_"):
                    methods.append(_format_fn_sig(sub))
            bases = [b_s for b in node.bases if (b_s := _unparse_safe(b, 20))]
            base_part = f"({', '.join(bases)})" if bases else ""
            part = f"class {node.name}{base_part}"
            if fields:
                part += f" fields=[{', '.join(fields[:10])}]"
            if methods:
                part += f" methods=[{'; '.join(methods[:8])}]"
            items.append(part)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            items.append(_format_fn_sig(node))
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and not t.id.startswith("_"):
                    if t.id in ("Base", "engine", "SessionLocal", "app", "router", "settings") or t.id.isupper():
                        items.append(f"var {t.id}")
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not node.target.id.startswith("_"):
            ann = _unparse_safe(node.annotation, 24)
            items.append(f"var {node.target.id}: {ann}" if ann else f"var {node.target.id}")
    return items


def _extract_sql_symbols(file_path: Path) -> list[str]:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    tables: list[str] = []
    for tbl_name, body in _SQL_CREATE_TABLE_RE.findall(raw):
        cols: list[str] = []
        for line in body.splitlines():
            clean = line.strip().rstrip(",")
            if not clean or clean.startswith("--"):
                continue
            first_tok = clean.split()[0].upper()
            if first_tok in ("PRIMARY", "FOREIGN", "UNIQUE", "CONSTRAINT", "CHECK", "INDEX"):
                continue
            cols.append(clean.split()[0].strip('"`'))
        clean_tbl = tbl_name.strip('"`')
        tables.append(f"TABLE {clean_tbl}({', '.join(cols[:12])})")
    return tables


def _extract_js_symbols(file_path: Path) -> list[str]:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    items: list[str] = []

    # Extract full TypeScript interface/enum fields and type definitions
    for m in re.finditer(
        r"^\s*export\s+(interface|enum)\s+([A-Za-z0-9_]+)[^{]*\{([^}]*)\}",
        raw,
        flags=re.MULTILINE | re.DOTALL,
    ):
        kind, name, body = m.group(1), m.group(2), m.group(3)
        fields = [
            " ".join(ln.strip().rstrip(";,").split())
            for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith(("//", "/*"))
        ]
        items.append(f"{kind} {name} {{ {'; '.join(fields[:10])} }}")

    for m in re.finditer(
        r"^\s*export\s+type\s+([A-Za-z0-9_]+)\s*=\s*([^\n;]+)",
        raw,
        flags=re.MULTILINE,
    ):
        items.append(f"type {m.group(1)} = {m.group(2).strip()[:90]}")

    pattern = (
        r"(?:window\.[A-Za-z0-9_]+\.([A-Za-z0-9_]+)"
        r"|(?:export\s+)?(?:async\s+)?function\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)"
        r"|export\s+const\s+([A-Za-z][A-Za-z0-9_]+)\s*(?::\s*[^=]+)?=\s*(?:\(([^)]*)\)|[^\n;]{1,60}))"
    )
    for m in re.findall(pattern, raw):
        win_name, fn_name, fn_args, comp_name, comp_args = m
        if win_name:
            items.append(f"export {win_name}")
        elif fn_name:
            items.append(f"fn {fn_name}({fn_args[:40].strip()})")
        elif comp_name:
            sig = f"({comp_args[:40].strip()})" if comp_args else ""
            items.append(f"export const {comp_name}{sig}")

    return list(dict.fromkeys(items))[:24]


def extract_file_interface_note(file_path: Path, workspace_dir: Path) -> dict[str, Any] | None:
    """Extracts a compact interface summary (types, classes, functions) for a file."""
    if not file_path.is_file():
        return None
    rel = file_path.relative_to(workspace_dir).as_posix()
    ext = file_path.suffix.lower()

    summary = ""
    symbols: list[str] = []

    if ext == ".py":
        try:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(raw, filename=rel)
            doc = ast.get_docstring(tree)
            if doc:
                summary = " ".join(doc.strip().splitlines()[:2])[:180]
        except Exception:
            pass
        symbols = _extract_python_symbols(file_path)
    elif ext in (".ts", ".tsx", ".js", ".jsx"):
        try:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            for ln in raw.splitlines()[:8]:
                s_ln = ln.strip()
                if s_ln.startswith(("//", "/*")):
                    summary = s_ln.lstrip("/* ").rstrip("*/ ").strip()[:180]
                    break
        except Exception:
            pass
        symbols = _extract_js_symbols(file_path)
    elif ext == ".sql":
        symbols = _extract_sql_symbols(file_path)
    elif file_path.name in ("docker-compose.yml", "docker-compose.yaml"):
        try:
            raw_y = file_path.read_text(encoding="utf-8", errors="replace")
            svc_names = re.findall(r"^\s{2}([a-zA-Z0-9_-]+):\s*$", raw_y, flags=re.MULTILINE)
            if svc_names:
                symbols = [f"services=[{', '.join(svc_names[:10])}]"]
        except Exception:
            pass

    if not symbols and not summary:
        return None

    return {
        "path": rel,
        "summary": summary,
        "symbols": symbols[:24],
    }


def update_workspace_code_notes(
    workspace_dir: Path | None,
    touched_rel_path: str | None = None,
) -> Path | None:
    if workspace_dir is None or not workspace_dir.is_dir():
        return None

    ws_root = workspace_dir.resolve()
    mem_dir = ws_root / ".agent_memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    notes_json_path = mem_dir / "file_notes.json"
    notes_md_path = mem_dir / "CODE_NOTES.md"

    notes_db: dict[str, dict[str, Any]] = {}
    if notes_json_path.is_file():
        try:
            loaded = json.loads(notes_json_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                notes_db = loaded
        except Exception:
            notes_db = {}

    if touched_rel_path and notes_db:
        clean_rel = touched_rel_path.strip().replace("\\", "/").lstrip("./")
        target_p = (ws_root / clean_rel).resolve()
        if target_p.is_relative_to(ws_root) and target_p.is_file():
            note = extract_file_interface_note(target_p, ws_root)
            if note is not None:
                notes_db[clean_rel] = note
            else:
                notes_db.pop(clean_rel, None)
        else:
            notes_db.pop(clean_rel, None)
    else:
        notes_db = {}
        try:
            for p in sorted(ws_root.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in _IGNORED_WS_DIRS or part.startswith(".") for part in p.parts):
                    continue
                note = extract_file_interface_note(p, ws_root)
                if note is not None:
                    notes_db[note["path"]] = note
        except OSError:
            pass

    notes_json_path.write_text(
        json.dumps(notes_db, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# Workspace Code Notes (Auto-Updated Functions, Classes & Data Types)",
        "",
    ]
    for rel_p in sorted(notes_db.keys()):
        entry = notes_db[rel_p]
        md_lines.append(f"## `{rel_p}`")
        if entry.get("summary"):
            md_lines.append(f"- **Summary:** {entry['summary']}")
        for sym in entry.get("symbols", []):
            md_lines.append(f"- `{sym}`")
        md_lines.append("")

    notes_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return notes_md_path


def build_workspace_symbol_map(workspace_dir: Path | None, max_chars: int = MAX_SYMBOL_MAP_CHARS) -> str:
    if workspace_dir is None or not workspace_dir.is_dir():
        return ""

    try:
        all_files = [
            p for p in sorted(workspace_dir.rglob("*"))
            if p.is_file() and not any(part in _IGNORED_WS_DIRS or part.startswith(".") for part in p.parts)
        ]
    except OSError:
        return ""

    stem_to_rel: dict[str, str] = {}
    for p in all_files:
        if p.suffix.lower() in (".py", ".js", ".jsx", ".ts", ".tsx"):
            stem_to_rel.setdefault(p.stem.lower(), p.relative_to(workspace_dir).as_posix())

    imported_by: dict[str, list[str]] = {}
    for p in all_files:
        rel = p.relative_to(workspace_dir).as_posix()
        if p.suffix.lower() == ".py":
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
                for node in ast.walk(tree):
                    mod_name = ""
                    if isinstance(node, ast.ImportFrom) and node.module:
                        mod_name = node.module.split(".")[-1].lower()
                    elif isinstance(node, ast.Import):
                        for al in node.names:
                            mod_name = al.name.split(".")[-1].lower()
                    if mod_name in stem_to_rel and stem_to_rel[mod_name] != rel:
                        target_rel = stem_to_rel[mod_name]
                        refs = imported_by.setdefault(target_rel, [])
                        if rel not in refs:
                            refs.append(rel)
            except Exception:
                pass

    lines: list[str] = []
    total_len = 0

    for p in all_files:
        rel = p.relative_to(workspace_dir).as_posix()
        note = extract_file_interface_note(p, workspace_dir)
        if not note:
            continue
        syms = note.get("symbols") or []
        summary_prefix = f"[{note['summary']}] " if note.get("summary") else ""
        dep_suffix = f" [imported by: {', '.join(imported_by[rel][:5])}]" if rel in imported_by else ""

        entry = f"{rel}: {summary_prefix}" + "; ".join(syms[:18]) + dep_suffix
        if total_len + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        total_len += len(entry) + 1

    return "\n".join(lines)


def build_cached_context_evidence(
    episodes: list[ProjectEpisodeRecord],
    workspace_dir: Path | None = None,
) -> tuple[EvidenceItem, ...]:
    items: list[EvidenceItem] = []

    if workspace_dir is not None and workspace_dir.is_dir():
        file_entries: list[str] = []
        try:
            for p in sorted(workspace_dir.rglob("*")):
                if any(part in _IGNORED_WS_DIRS or part.startswith(".") for part in p.parts):
                    continue
                if p.is_file():
                    rel = p.relative_to(workspace_dir).as_posix()
                    file_entries.append(f"{rel} ({p.stat().st_size}B)")
                    if len(file_entries) >= 80:
                        break
        except OSError:
            pass
        if file_entries:
            items.append(
                EvidenceItem(
                    id=SpecId("workspace_files_map"),
                    source="workspace_cache",
                    content="Existing workspace files: " + ", ".join(file_entries),
                    priority=10,
                )
            )

        sym_map = build_workspace_symbol_map(workspace_dir, max_chars=MAX_SYMBOL_MAP_CHARS)
        if sym_map:
            items.append(
                EvidenceItem(
                    id=SpecId("workspace_symbol_map"),
                    source=".agent_memory/CODE_NOTES.md",
                    content=(
                        "Workspace Code Notes — exact exported classes, methods, functions & TypeScript types "
                        "(ONLY import/call symbols listed here, or add missing ones via fs__patch / missing_upstream):\n"
                        + sym_map
                    ),
                    priority=10,
                )
            )

        spec_files: list[Path] = []
        for fixed_name in (
            "PROJECT_STATUS.md",
            "architecture.md",
            "architecture_spec.md",
            "SPECIFICATION.md",
            "master_specification_summary.md",
            "schema.sql",
            "db/schema.sql",
            "frontend/src/types/index.ts",
            "frontend/src/api/client.ts",
            "frontend/src/api/endpoints.ts",
        ):
            cand = workspace_dir / fixed_name
            if cand.is_file() and cand not in spec_files:
                spec_files.append(cand)

        for p_md in sorted(workspace_dir.glob("*.md")):
            if p_md.is_file() and p_md not in spec_files and len(spec_files) < 8:
                spec_files.append(p_md)

        for idx_doc, cand in enumerate(spec_files[:8], start=1):
            try:
                raw_doc = cand.read_text(encoding="utf-8", errors="replace").strip()
                if raw_doc:
                    rel_doc = cand.relative_to(workspace_dir).as_posix()
                    items.append(
                        EvidenceItem(
                            id=SpecId(f"workspace_spec_doc_{idx_doc}"),
                            source=rel_doc,
                            content=(
                                f"[GROUND TRUTH FILE '{rel_doc}' — OBEY EXACT TYPES, ROUTES & NAMES FROM HERE]:\n"
                                + raw_doc[:2600]
                            ),
                            priority=10 if idx_doc <= 5 else 9,
                        )
                    )
            except OSError:
                pass

    for idx, ep in enumerate(episodes[:3], start=1):
        art_str = f" | Artifacts: {', '.join(ep.artifacts)}" if ep.artifacts else ""
        summary_text = (
            f"Past Run '{ep.run_id}' (status='{ep.outcome_status}', pipeline='{ep.pipeline_id}'): "
            f"Task={ep.task_summary} | Outcome={ep.outcome_summary}{art_str}"
        )
        if ep.outcome_status == "failed":
            summary_text += " | This attempt failed; use its failure detail to avoid repeating the same blocked approach."
        safe_id = f"cached_episode_{idx}"
        items.append(
            EvidenceItem(
                id=SpecId(safe_id),
                source="cached_context",
                content=summary_text,
                priority=12 - idx,
            )
        )

    return tuple(items)


def load_skill_texts_for_agent(
    conn: sqlite3.Connection,
    *,
    declared_skills: tuple[str, ...],
    agent_profile: str,
    workspace_dir: Path | None = None,
    runtime_home: Path | None = None,
    include_shared: bool = True,
) -> tuple[str, ...]:
    collected: dict[str, str] = {}

    for slug in declared_skills:
        candidates: list[Path] = []
        if workspace_dir is not None:
            candidates.append(workspace_dir / ".agent_memory" / "skills" / f"{slug}.md")
            candidates.append(workspace_dir / "skills" / slug / "SKILL.md")
        if runtime_home is not None:
            candidates.append(runtime_home / "skills" / slug / "SKILL.md")
            candidates.append(runtime_home / "skills" / f"{slug}.md")

        for cand in candidates:
            if cand.is_file():
                try:
                    raw = cand.read_text(encoding="utf-8", errors="replace").strip()
                    if raw:
                        collected[slug] = f"[Skill: {slug}]\n{raw[:MAX_SKILL_CONTENT_CHARS]}"
                        break
                except OSError:
                    pass

    db_skills = list_skills(
        conn,
        workspace=workspace_dir,
        profile=agent_profile,
        slugs=declared_skills,
        limit=10,
    )
    for sk in db_skills:
        if sk.slug not in collected:
            collected[sk.slug] = f"[Skill: {sk.slug} — {sk.title}]\n{sk.content}"

    shared_skill_dirs: list[Path] = []
    if include_shared and workspace_dir is not None:
        shared_skill_dirs.append(workspace_dir / ".agent_memory" / "skills")
    if include_shared and runtime_home is not None:
        shared_skill_dirs.append(runtime_home / "skills" / "shared")

    for s_dir in shared_skill_dirs:
        if not s_dir.is_dir():
            continue
        shared_files = [p for p in sorted(s_dir.glob("*.md")) if not p.stem.startswith("auto_lesson_")]
        for md_file in shared_files[:10]:
            slug_name = md_file.stem
            if slug_name in collected:
                continue
            try:
                raw = md_file.read_text(encoding="utf-8", errors="replace").strip()
                if raw:
                    collected[slug_name] = f"[Shared Skill: {slug_name}]\n{raw[:MAX_SKILL_CONTENT_CHARS]}"
            except OSError:
                pass

    return tuple(collected.values())
