from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess


@dataclass(frozen=True, slots=True)
class WorktreeHandle:
    path: Path
    branch: str
    run_id: str
    node_id: str


@dataclass(frozen=True, slots=True)
class WorktreeMergeResult:
    ok: bool
    merged_sha: str | None = None
    conflicts: tuple[str, ...] = ()
    error: str | None = None


def _run_git(cwd: Path, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _sanitize_ref(part: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", part.strip())[:48] or "branch"


def is_git_repo(repo_root: Path) -> bool:
    res = _run_git(repo_root, "rev-parse", "--is-inside-work-tree")
    return res.returncode == 0 and res.stdout.strip().lower() == "true"


def create_worktree(
    repo_root: Path,
    *,
    run_id: str,
    node_id: str,
    base_ref: str = "HEAD",
) -> WorktreeHandle:
    """Create an isolated git worktree under ``<repo_root>/.agent_worktrees/``."""
    safe_run = _sanitize_ref(run_id)
    safe_node = _sanitize_ref(node_id)
    branch = f"ar/{safe_run}/{safe_node}"
    wt_dir = (repo_root / ".agent_worktrees" / f"{safe_run}_{safe_node}").resolve()
    wt_dir.parent.mkdir(parents=True, exist_ok=True)

    # Clean up stale worktree if it already exists from a prior crashed attempt
    if wt_dir.exists():
        _run_git(repo_root, "worktree", "remove", "--force", str(wt_dir))
    _run_git(repo_root, "branch", "-D", branch)

    res = _run_git(repo_root, "worktree", "add", "-b", branch, str(wt_dir), base_ref)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to create git worktree at '{wt_dir}': {(res.stderr or res.stdout).strip()}"
        )

    return WorktreeHandle(path=wt_dir, branch=branch, run_id=run_id, node_id=node_id)


def merge_worktree(
    repo_root: Path,
    handle: WorktreeHandle,
    *,
    commit_message: str | None = None,
) -> WorktreeMergeResult:
    """Commit worktree changes (if any) and merge its branch into ``repo_root``."""
    status = _run_git(handle.path, "status", "--porcelain")
    if status.returncode == 0 and status.stdout.strip():
        _run_git(handle.path, "add", "-A")
        msg = commit_message or f"agent-runtime({handle.node_id}): parallel branch output"
        commit_res = _run_git(
            handle.path,
            "-c",
            "user.name=Agent Runtime",
            "-c",
            "user.email=agent-runtime@local",
            "commit",
            "-m",
            msg,
        )
        if commit_res.returncode != 0:
            return WorktreeMergeResult(
                ok=False,
                error=f"Commit failed in worktree: {(commit_res.stderr or commit_res.stdout).strip()}",
            )

    merge_res = _run_git(
        repo_root,
        "-c",
        "user.name=Agent Runtime",
        "-c",
        "user.email=agent-runtime@local",
        "merge",
        "--no-ff",
        handle.branch,
        "-m",
        f"Merge parallel branch {handle.branch}",
    )
    if merge_res.returncode != 0:
        conf_res = _run_git(repo_root, "diff", "--name-only", "--diff-filter=U")
        conflicts = tuple(
            ln.strip() for ln in (conf_res.stdout or "").splitlines() if ln.strip()
        )
        _run_git(repo_root, "merge", "--abort")
        return WorktreeMergeResult(
            ok=False,
            conflicts=conflicts,
            error=(merge_res.stderr or merge_res.stdout).strip(),
        )

    sha_res = _run_git(repo_root, "rev-parse", "HEAD")
    return WorktreeMergeResult(
        ok=True,
        merged_sha=sha_res.stdout.strip() if sha_res.returncode == 0 else None,
    )


def remove_worktree(
    repo_root: Path,
    handle: WorktreeHandle,
    *,
    delete_branch: bool = True,
) -> None:
    """Remove a worktree directory and optionally delete its temporary branch."""
    _run_git(repo_root, "worktree", "remove", "--force", str(handle.path))
    if delete_branch:
        _run_git(repo_root, "branch", "-D", handle.branch)
