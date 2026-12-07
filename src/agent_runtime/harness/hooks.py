from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import re
import uuid

import yaml

from agent_runtime.security.path_jail import safe_resolve_path_within_workspace


MAX_ACTIVE_TASK_HOOKS = 5
MAX_HOOK_INSTRUCTION_CHARS = 1800


def matching_task_hook_instructions(workspace_dir: Path | None, task_text: str) -> list[tuple[str, str]]:
    """Load enabled, text-only task hooks from the workspace runtime config."""
    if workspace_dir is None:
        return []
    config_path = next(
        (workspace_dir / name for name in (".agent-runtime.yml", ".agent-runtime.yaml") if (workspace_dir / name).is_file()),
        None,
    )
    if config_path is None:
        return []
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    if not isinstance(config, Mapping) or not isinstance(config.get("task_hooks"), list):
        return []

    normalized_task = " ".join(re.findall(r"[\w.-]+", task_text.lower()))
    matches: list[tuple[str, str]] = []
    for hook in config["task_hooks"]:
        if not isinstance(hook, Mapping) or hook.get("enabled", True) is not True:
            continue
        hook_id = str(hook.get("id") or "").strip()[:80]
        instructions = str(hook.get("instructions") or "").strip()[:MAX_HOOK_INSTRUCTION_CHARS]
        match_all = hook.get("match_all", [])
        match_any = hook.get("match_any", [])
        if not hook_id or not instructions or not isinstance(match_all, list) or not isinstance(match_any, list):
            continue
        all_terms = [str(term).strip().lower() for term in match_all if str(term).strip()]
        any_terms = [str(term).strip().lower() for term in match_any if str(term).strip()]
        if all_terms and not all(term in normalized_task for term in all_terms):
            continue
        if any_terms and not any(term in normalized_task for term in any_terms):
            continue
        if not all_terms and not any_terms:
            continue
        matches.append((hook_id, instructions))
        if len(matches) >= MAX_ACTIVE_TASK_HOOKS:
            break
    return matches


def render_task_hook_context(hooks: list[tuple[str, str]]) -> str:
    if not hooks:
        return ""
    blocks = [f"[{hook_id}]\n{instructions}" for hook_id, instructions in hooks]
    return "PROJECT TASK HOOKS (reviewed rules from .agent-runtime.yml):\n" + "\n\n".join(blocks)


def read_task_hook_state(workspace: Path | str) -> dict[str, list[dict[str, object]]]:
    """Read active project hooks and review-only proposals from a workspace."""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Workspace directory does not exist")
    active: list[dict[str, object]] = []
    proposals: list[dict[str, object]] = []

    config_path = safe_resolve_path_within_workspace(".agent-runtime.yml", root)
    if config_path.is_file():
        parsed = yaml.safe_load(config_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(parsed, Mapping) and isinstance(parsed.get("task_hooks"), list):
            active = [dict(item) for item in parsed["task_hooks"] if isinstance(item, Mapping) and item.get("enabled", True) is True]

    proposal_path = safe_resolve_path_within_workspace(".agent_memory/hook_proposals.json", root)
    if proposal_path.is_file():
        data = json.loads(proposal_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, Mapping) and isinstance(data.get("proposals"), list):
            proposals = [dict(item) for item in data["proposals"] if isinstance(item, Mapping)]
    return {"active": active, "proposals": proposals}


def review_task_hook_proposal(
    workspace: Path | str,
    proposal_id: str,
    *,
    activate: bool,
) -> dict[str, object]:
    """Activate a reviewed proposal in .agent-runtime.yml or mark it dismissed."""
    root = Path(workspace).expanduser().resolve()
    state = read_task_hook_state(root)
    proposal = next((p for p in state["proposals"] if p.get("id") == proposal_id), None)
    if proposal is None:
        raise KeyError(f"Hook proposal '{proposal_id}' was not found")

    proposals_path = safe_resolve_path_within_workspace(".agent_memory/hook_proposals.json", root)
    config_path = safe_resolve_path_within_workspace(".agent-runtime.yml", root)
    if activate:
        hook_id = str(proposal.get("id") or "")[:80]
        instructions = str(proposal.get("instructions") or "").strip()[:MAX_HOOK_INSTRUCTION_CHARS]
        match_all = proposal.get("match_all")
        match_any = proposal.get("match_any")
        if not hook_id or not instructions or not isinstance(match_all, list) or not isinstance(match_any, list):
            raise ValueError("Hook proposal is missing valid id, instructions, or match terms")
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        except Exception as exc:
            raise ValueError(f"Could not parse .agent-runtime.yml: {exc}") from exc
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError(".agent-runtime.yml must contain a YAML object")
        hooks = config.get("task_hooks", [])
        if not isinstance(hooks, list):
            raise ValueError("task_hooks in .agent-runtime.yml must be a list")
        new_hook = {
            "id": hook_id,
            "enabled": True,
            "match_all": [str(v) for v in match_all if str(v).strip()][:8],
            "match_any": [str(v) for v in match_any if str(v).strip()][:8],
            "instructions": instructions,
        }
        hooks = [h for h in hooks if not isinstance(h, Mapping) or h.get("id") != hook_id]
        hooks.append(new_hook)
        config["task_hooks"] = hooks[:50]
        _atomic_write_text(config_path, yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        proposal["status"] = "active"
    else:
        proposal["status"] = "dismissed"

    payload = {
        "schema_version": 1,
        "proposals": state["proposals"],
    }
    # Keep proposal metadata from the existing file while updating only its review status.
    try:
        current = json.loads(proposals_path.read_text(encoding="utf-8")) if proposals_path.is_file() else {}
        if isinstance(current, Mapping):
            payload.update({k: v for k, v in current.items() if k != "proposals"})
    except Exception:
        pass
    _atomic_write_text(proposals_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return proposal


def create_task_hook(
    workspace: Path | str,
    *,
    title: str,
    instructions: str,
    match_any: list[str] | None = None,
    match_all: list[str] | None = None,
) -> dict[str, object]:
    """Create a user-reviewed, text-only task hook in the workspace config."""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Workspace directory does not exist")
    title = " ".join(title.split())[:120]
    instructions = instructions.strip()[:MAX_HOOK_INSTRUCTION_CHARS]

    def terms(values: list[str] | None) -> list[str]:
        if not isinstance(values, list):
            return []
        result: list[str] = []
        for value in values:
            term = " ".join(str(value).split()).lower()[:80]
            if term and term not in result:
                result.append(term)
        return result[:8]

    any_terms = terms(match_any)
    all_terms = terms(match_all)
    if not title or not instructions:
        raise ValueError("Hook title and instructions are required")
    if not any_terms and not all_terms:
        raise ValueError("Add at least one match term")

    config_path = safe_resolve_path_within_workspace(".agent-runtime.yml", root)
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    except Exception as exc:
        raise ValueError(f"Could not parse .agent-runtime.yml: {exc}") from exc
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(".agent-runtime.yml must contain a YAML object")
    hooks = config.get("task_hooks", [])
    if not isinstance(hooks, list):
        raise ValueError("task_hooks in .agent-runtime.yml must be a list")
    if len(hooks) >= 50:
        raise ValueError("Workspace already has the maximum of 50 task hooks")
    hook_id = re.sub(r"[^a-z0-9_-]+", "_", title.lower()).strip("_")[:48] or "task_hook"
    existing = {str(hook.get("id")) for hook in hooks if isinstance(hook, Mapping)}
    base_id = hook_id
    suffix = 2
    while hook_id in existing:
        hook_id = f"{base_id}_{suffix}"
        suffix += 1
    hook: dict[str, object] = {
        "id": hook_id,
        "title": title,
        "enabled": True,
        "match_all": all_terms,
        "match_any": any_terms,
        "instructions": instructions,
    }
    hooks.append(hook)
    config["task_hooks"] = hooks
    _atomic_write_text(config_path, yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    return hook


def delete_task_hook(workspace: Path | str, hook_id: str) -> None:
    """Remove one active task hook from the workspace config."""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Workspace directory does not exist")
    config_path = safe_resolve_path_within_workspace(".agent-runtime.yml", root)
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    except Exception as exc:
        raise ValueError(f"Could not parse .agent-runtime.yml: {exc}") from exc
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(".agent-runtime.yml must contain a YAML object")
    hooks = config.get("task_hooks", [])
    if not isinstance(hooks, list):
        raise ValueError("task_hooks in .agent-runtime.yml must be a list")
    kept = [hook for hook in hooks if not isinstance(hook, Mapping) or hook.get("id") != hook_id]
    if len(kept) == len(hooks):
        raise KeyError(f"Active task hook '{hook_id}' was not found")
    config["task_hooks"] = kept
    _atomic_write_text(config_path, yaml.safe_dump(config, allow_unicode=True, sort_keys=False))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)
