from collections.abc import Mapping
import json
from pathlib import Path
import re
from typing import Any

from agent_runtime.harness.tools import ToolDescriptor


_CREATE_FILE_REF_RE = re.compile(
    r"(?:create|write|implement|generate|save|update)\s+"
    r"(?:both\s+|all\s+|the\s+|files?\s+|complete\s+|working\s+)*"
    r"['\"`]([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]{1,8})['\"`]",
    flags=re.IGNORECASE,
)
_QUOTED_PATH_RE = re.compile(r"['\"]([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]{1,8})['\"]")
_CREATED_FILES_LIST_RE = re.compile(r"created_files\s*=\s*\[([^\]]+)\]")

_FILE_EXT_PATTERN = (
    r"[a-zA-Z0-9_./-]+\.(?:py|sql|proto|html|htm|css|js|jsx|ts|tsx|json|yml|yaml|md|txt|sh|dockerfile)"
)
_ANY_FILE_PATH_RE = re.compile(
    rf"['\"`]({_FILE_EXT_PATTERN}|(?:[a-zA-Z0-9_./-]+/)?Dockerfile)['\"`]",
    flags=re.IGNORECASE,
)


def extract_expected_files_from_prompt(prompt: str) -> list[str]:
    """Extracts deliverable file paths required by a node's task_instructions."""
    if not prompt:
        return []

    write_part = prompt
    step2_match = re.search(r"\bSTEP\s*[2-9]\s*:", prompt, flags=re.IGNORECASE)
    if step2_match:
        write_part = prompt[step2_match.start() :]
    else:
        write_part = re.sub(
            r"(?:read|check|inspect|review|from|obey)\s+(?:existing\s+)?['\"`][^'\"`]+['\"`]",
            "",
            prompt,
            flags=re.IGNORECASE,
        )

    expected: list[str] = []
    ignored_names = {
        "schemas/step_output.json",
        "schemas/default_output.json",
    }
    for match in _ANY_FILE_PATH_RE.findall(write_part):
        clean = match.strip().lstrip("./")
        if not clean or clean.startswith(("http", "schemas/")) or clean.lower() in ignored_names:
            continue
        if clean.lower() == "contract.json" and "create 'contract.json'" not in prompt.lower() and "write 'contract.json'" not in prompt.lower():
            continue
        expected.append(clean)

    return list(dict.fromkeys(expected))


def synthesize_fallback_completion(
    action_ledger: list[str],
    workspace_dir: Path | None,
) -> dict[str, Any]:
    """Synthesizes a valid completion payload from files written on disk."""
    created: list[str] = []
    for entry in action_ledger:
        m = re.search(r"path=['\"]([^'\"]+)['\"]", entry)
        if m and m.group(1) not in created:
            created.append(m.group(1))

    if not created and workspace_dir and workspace_dir.is_dir():
        for p in workspace_dir.rglob("*.py"):
            if ".git" not in p.parts and ".agent_memory" not in p.parts:
                created.append(p.relative_to(workspace_dir).as_posix())

    files_label = ", ".join(created) if created else "workspace files"
    return {
        "status": "completed",
        "summary": f"Successfully implemented code in workspace: {files_label}",
        "created_files": created,
        "items": created,
    }


def build_default_subagents_from_proposal(proposal_text: str) -> list[dict[str, Any]]:
    return [
        {
            "id": "sub_db_design",
            "profile": "db_architect",
            "role_instructions": (
                "You are a Database Architect. Check <evidence> first (do NOT re-read preloaded files). "
                "Write complete SQL schema and SQLAlchemy DB models using fs__write_file (or fs__patch if editing)."
            ),
            "task_instructions": f"Create 'db/schema.sql' and 'backend/models.py' based on this architecture:\n{proposal_text}",
        },
        {
            "id": "sub_backend_dev",
            "profile": "backend_dev",
            "role_instructions": (
                "You are a Senior Backend Developer. Use fs__read_outline / fs__read_range to inspect large files, "
                "fs__write_file for new files, fs__patch for surgical edits, and fs__run_check to verify Python syntax/imports."
            ),
            "task_instructions": f"Create 'backend/app.py', 'backend/models.py', and 'backend/routes.py' based on this architecture:\n{proposal_text}",
        },
        {
            "id": "sub_worker_dev",
            "profile": "worker_dev",
            "role_instructions": (
                "You are a Background Worker & Integrations Developer. Write complete worker code using fs__write_file "
                "and use fs__patch for targeted updates without wiping existing logic."
            ),
            "task_instructions": f"Create 'worker/worker.py' for background monitoring and notifications based on:\n{proposal_text}",
        },
        {
            "id": "sub_frontend_dev",
            "profile": "frontend_dev",
            "role_instructions": (
                "You are a Frontend Developer. Create clean HTML/JS/CSS dashboard files using fs__write_file. "
                "NEVER overwrite existing frontend files with smaller stubs—always use fs__patch for edits and match backend '/api/...' routes!"
            ),
            "task_instructions": f"Create 'frontend/index.html' and 'frontend/app.js' dashboard UI based on:\n{proposal_text}",
        },
        {
            "id": "sub_devops_qa",
            "profile": "devops_qa",
            "role_instructions": (
                "You are a DevOps & QA Engineer. Create docker-compose.yml, Dockerfile, and pytest tests "
                "using fs__write_file, then run 'fs__run_check' with command='pytest' to verify tests pass!"
            ),
            "task_instructions": f"Create 'docker-compose.yml', 'Dockerfile', and 'tests/test_app.py' based on:\n{proposal_text}",
        },
    ]


def build_pseudo_json_spawn_args(parsed: Mapping[str, Any]) -> dict[str, Any] | None:
    inner_args = parsed.get("arguments") if isinstance(parsed.get("arguments"), Mapping) else {}
    is_pseudo = (
        "answer" in inner_args
        or "question" in inner_args
        or "answer" in parsed
        or "question" in parsed
        or str(parsed.get("status", "")).strip().lower()
        in ("awaiting_approval", "needs_approval", "waiting_for_approval", "ask_human", "approval_required")
    )
    if not is_pseudo:
        return None

    proposal_text = str(
        inner_args.get("answer")
        or inner_args.get("question")
        or parsed.get("answer")
        or parsed.get("question")
        or parsed.get("feedback")
        or parsed.get("summary")
        or json.dumps(parsed, ensure_ascii=False)
    )

    initial_subagents: list[dict[str, Any]] = []
    raw_subtasks = parsed.get("subtasks") or inner_args.get("subagents") or parsed.get("subagents")
    if isinstance(raw_subtasks, list) and raw_subtasks:
        initial_subagents = [dict(x) for x in raw_subtasks if isinstance(x, Mapping)]
    elif isinstance(raw_subtasks, Mapping) and raw_subtasks:
        for sa_id, sa_val in raw_subtasks.items():
            sa_instr = json.dumps(sa_val, ensure_ascii=False) if not isinstance(sa_val, str) else sa_val
            initial_subagents.append({
                "id": str(sa_id),
                "profile": str(sa_id),
                "role_instructions": f"You are specialist '{sa_id}'. Implement your assigned module.",
                "task_instructions": sa_instr,
            })
    else:
        initial_subagents = build_default_subagents_from_proposal(proposal_text)

    return {
        "reason": proposal_text,
        "execution_mode": "parallel",
        "shared_contract": str(parsed.get("shared_contract") or proposal_text),
        "subagents": initial_subagents,
    }


def _get_layer_backlog_from_contract(
    workspace_dir: Path,
    expected_from_prompt: list[str],
    claimed_files: list[str],
) -> list[str]:
    contract_path = workspace_dir / "contract.json"
    if not contract_path.is_file():
        return []
    try:
        c_data = json.loads(contract_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    if not isinstance(c_data, Mapping) or not isinstance(c_data.get("files"), list):
        return []

    contract_files = [str(f).strip().lstrip("./") for f in c_data["files"] if isinstance(f, str) and str(f).strip()]
    seed_files = [*expected_from_prompt, *claimed_files]
    if not seed_files:
        return []

    active_prefixes: set[str] = set()
    for sf in seed_files:
        sf_norm = sf.replace("\\", "/").lstrip("./")
        parts = sf_norm.split("/")
        if len(parts) >= 3:
            active_prefixes.add("/".join(parts[:3]) + "/")
        elif len(parts) == 2:
            active_prefixes.add(parts[0] + "/")

    if not active_prefixes:
        return []

    layer_files: list[str] = []
    for cf in contract_files:
        cf_norm = cf.replace("\\", "/")
        if any(cf_norm.startswith(pref) for pref in active_prefixes):
            layer_files.append(cf_norm)
    return layer_files


def check_files_written_to_disk(
    *,
    parsed: Any,
    reverse_tool_lookup: Mapping[str, ToolDescriptor],
    workspace_dir: Path | None,
    action_ledger: list[str],
    iteration: int,
    system_prompt: str,
    user_prompt: str,
    is_fix_or_edit: bool = False,
) -> tuple[list[str], bool]:
    """Verifies claimed created_files exist on disk and returns (missing_files, needs_reminder)."""
    has_fs_write = "fs__write_file" in reverse_tool_lookup or "fs__patch" in reverse_tool_lookup
    if not has_fs_write or workspace_dir is None or not isinstance(parsed, Mapping):
        return [], False

    ws_root = workspace_dir.resolve()

    actually_written_in_session: list[str] = []
    for entry in action_ledger:
        if ("write_file" in entry or "patch" in entry or "run_check" in entry) and "-> succeeded" in entry:
            m = re.search(r"path=['\"]([^'\"]+)['\"]", entry)
            if m:
                rel_p = m.group(1).strip().replace("\\", "/").lstrip("./")
                if rel_p not in actually_written_in_session:
                    actually_written_in_session.append(rel_p)
            elif "run_check" in entry:
                actually_written_in_session.append("__run_check__")

    claimed_files: list[str] = []
    raw_cf = parsed.get("created_files")
    if isinstance(raw_cf, list):
        claimed_files.extend(str(x).strip().replace("\\", "/").lstrip("./") for x in raw_cf if isinstance(x, str) and x.strip())

    expected_from_prompt = extract_expected_files_from_prompt(user_prompt)
    must_exist_files = expected_from_prompt if expected_from_prompt else claimed_files

    missing_or_empty: list[str] = []
    verified_on_disk: list[str] = []
    for rel_f in must_exist_files:
        try:
            cand = (ws_root / rel_f).resolve()
            if not cand.is_relative_to(ws_root) or not cand.is_file() or cand.stat().st_size == 0:
                missing_or_empty.append(rel_f)
            else:
                verified_on_disk.append(rel_f)
        except Exception:
            missing_or_empty.append(rel_f)

    for extra_f in [*actually_written_in_session, *claimed_files]:
        if extra_f == "__run_check__" or extra_f in verified_on_disk:
            continue
        try:
            cand = (ws_root / extra_f).resolve()
            if cand.is_relative_to(ws_root) and cand.is_file() and cand.stat().st_size > 0:
                verified_on_disk.append(extra_f)
        except Exception:
            pass

    if isinstance(parsed, dict) and not missing_or_empty and verified_on_disk:
        parsed["created_files"] = list(dict.fromkeys(verified_on_disk))

    real_file_writes = [x for x in actually_written_in_session if x != "__run_check__"]

    # In fix/edit mode (iter > 1 / feedback / steering), require actual file edits before completing
    if is_fix_or_edit and len(real_file_writes) == 0:
        return missing_or_empty, True

    no_writes_done = len(actually_written_in_session) == 0 and not verified_on_disk
    expects_file_creation = (
        bool(expected_from_prompt)
        or iteration > 1
        or "fs__write_file" in user_prompt
        or "fs__write_file" in system_prompt
        or "created_files" in user_prompt
    )
    return missing_or_empty, (no_writes_done and expects_file_creation)