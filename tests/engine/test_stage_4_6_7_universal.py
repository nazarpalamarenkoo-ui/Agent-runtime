from __future__ import annotations

import json
from pathlib import Path
import subprocess
import pytest

from agent_runtime.common.worktree import (
    create_worktree,
    is_git_repo,
    merge_worktree,
    remove_worktree,
)
from agent_runtime.context.repo_map import build_repo_map
from agent_runtime.tools import web_mcp_server


def test_repo_map_extracts_multilanguage_symbols_and_skips_ignored(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "node_modules").mkdir()

    (tmp_path / "src" / "app.py").write_text(
        "class OrderService:\n    def create_order(self, x):\n        return x\n\ndef boot():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "kernel.rs").write_text(
        "pub struct PageTable {}\npub fn init_paging() {}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "gdt.c").write_text(
        "struct GdtEntry { int limit; };\nvoid gdt_load(int ptr) {}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "boot.asm").write_text(
        "global _start\n_start:\n    hlt\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "App.tsx").write_text(
        "export interface User { id: string }\nexport function Dashboard() { return null }\n",
        encoding="utf-8",
    )
    (tmp_path / "node_modules" / "ignored.js").write_text(
        "export function shouldNotAppear() {}\n",
        encoding="utf-8",
    )

    rendered = build_repo_map(tmp_path)
    assert "src/app.py" in rendered
    assert "class OrderService(create_order)" in rendered
    assert "def boot()" in rendered
    assert "src/kernel.rs" in rendered
    assert "struct PageTable" in rendered
    assert "fn init_paging" in rendered
    assert "src/gdt.c" in rendered
    assert "fn gdt_load()" in rendered
    assert "src/boot.asm" in rendered
    assert "_start" in rendered
    assert "src/App.tsx" in rendered
    assert "interface User" in rendered
    assert "shouldNotAppear" not in rendered


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@local", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )


def test_git_worktree_create_merge_and_conflict(tmp_path: Path) -> None:
    _git(tmp_path, "init")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "initial")

    assert is_git_repo(tmp_path) is True

    # 1. Clean parallel branch merge
    wt1 = create_worktree(tmp_path, run_id="run_1", node_id="vmm")
    assert wt1.path.is_dir()
    (wt1.path / "vmm.c").write_text("void vmm_init() {}\n", encoding="utf-8")

    res1 = merge_worktree(tmp_path, wt1)
    assert res1.ok is True
    assert res1.merged_sha is not None
    assert (tmp_path / "vmm.c").is_file()
    remove_worktree(tmp_path, wt1)
    assert not wt1.path.exists()

    # 2. Conflict detection & clean abort
    wt2 = create_worktree(tmp_path, run_id="run_2", node_id="branch_a")
    (wt2.path / "README.md").write_text("branch_a change\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("main change\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-m", "main edit")

    res2 = merge_worktree(tmp_path, wt2)
    assert res2.ok is False
    assert "README.md" in res2.conflicts
    remove_worktree(tmp_path, wt2)


@pytest.mark.asyncio
async def test_web_mcp_browser_open_local_port_guard_and_close() -> None:
    with pytest.raises(Exception, match="SECURITY_DENIED"):
        await web_mcp_server.browser_open_local(port=80, path="/")

    closed = json.loads(await web_mcp_server.browser_close())
    assert closed["ok"] is True
