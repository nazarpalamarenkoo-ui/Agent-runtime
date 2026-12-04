import json
from pathlib import Path
import sys
import pytest

from agent_runtime.common.ids import CallId
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.harness.tools import ToolExecutionFailed
from agent_runtime.mcp.contracts import McpRecipe, WorkingDirKind
from agent_runtime.mcp.executor import McpToolExecutor
from agent_runtime.mcp.recipes import ResolvedRecipe
from agent_runtime.mcp.session import McpSession
from agent_runtime.security.contracts import DenylistViolation, PathJailViolation
from agent_runtime.security.path_jail import safe_open_read, safe_open_write


def test_safe_open_write_blocks_git_directory_and_traversal(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    sibling = tmp_path / "workspace-sibling"
    sibling.mkdir()

    # 1. Workspace escape and prefix collision
    with pytest.raises(PathJailViolation):
        safe_open_write("../outside.txt", "pwned", ws)

    with pytest.raises(PathJailViolation):
        safe_open_write("../workspace-sibling/pwned.txt", "pwned", ws)

    # 2. Block writes to .git/ (hooks, config, any case)
    for git_target in (
        ".git/config",
        ".git/hooks/pre-commit",
        ".GIT/hooks/post-checkout",
        "subdir/.git/hooks/pre-push",
    ):
        with pytest.raises(PathJailViolation, match=r"\.git"):
            safe_open_write(git_target, "#!/bin/sh\necho pwned", ws)

    assert not (ws / ".git").exists()


def test_safe_open_write_blocks_ntfs_junction_escape(tmp_path: Path):
    if sys.platform != "win32":
        pytest.skip("Windows NTFS Junction test")

    import _winapi

    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside_target"
    outside.mkdir()

    junction = ws / "escaped_dir"
    _winapi.CreateJunction(str(outside), str(junction))

    with pytest.raises(PathJailViolation):
        safe_open_write("escaped_dir/pwned.txt", "malicious", ws)

    assert not (outside / "pwned.txt").exists()


def test_safe_open_write_blocks_denylist_ads_and_reserved_names(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    runtime_home = tmp_path / "runtime_home"
    runtime_home.mkdir(exist_ok=True)

    for secret_name in (".env", ".env.production", "private.pem", "id_rsa", ".npmrc", "vault.kdbx"):
        with pytest.raises(DenylistViolation):
            safe_open_write(secret_name, "SECRET=1", ws, runtime_home=runtime_home)
        assert not (ws / secret_name).exists()

    for bad_path in ("file.txt:hidden_stream", "con.txt", "nul", "bad_dot."):
        with pytest.raises(PathJailViolation):
            safe_open_write(bad_path, "data", ws)


@pytest.mark.asyncio
async def test_file_mcp_server_write_patch_list_dir_and_adversarial_rejection(tmp_path: Path):
    ws = tmp_path / "project_ws"
    ws.mkdir()
    # Create .git and .env which must be hidden in list_dir and write-protected
    (ws / ".git" / "hooks").mkdir(parents=True)
    (ws / ".env").write_text("SECRET_KEY=123", encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    server_script = repo_root / "scripts" / "file_mcp_server.py"

    recipe = McpRecipe(
        slug="fs",
        version="1.0.0",
        command=sys.executable,
        args=(str(server_script),),
        working_dir=WorkingDirKind.workspace,
        operations={
            "read": ToolEffect.read,
            "list_dir": ToolEffect.read,
            "write_file": ToolEffect.write,
            "patch": ToolEffect.write,
        },
    )
    resolved = ResolvedRecipe(recipe=recipe, resolved_executable=Path(sys.executable))
    session = McpSession(resolved=resolved, workspace_dir=ws)
    await session.start()

    try:
        executor = McpToolExecutor(lambda _: session, {"fs": recipe})

        # 1. Write src/index.html
        w_res = await executor.execute(
            CallId("c1"),
            "fs",
            "write_file",
            {"path": "src/index.html", "content": "<h1>Old Title</h1>\n<p>Section 1</p>\n"},
        )
        assert json.loads(w_res)["status"] == "ok"
        assert safe_open_read("src/index.html", ws) == "<h1>Old Title</h1>\n<p>Section 1</p>\n"

        # 2. Apply patch
        p_res = await executor.execute(
            CallId("c2"),
            "fs",
            "patch",
            {
                "path": "src/index.html",
                "old_text": "<h1>Old Title</h1>",
                "new_text": "<h1>New Landing Title</h1>",
            },
        )
        assert json.loads(p_res)["status"] == "patched"
        assert "<h1>New Landing Title</h1>" in safe_open_read("src/index.html", ws)

        # 3. Ambiguous or missing patch must fail without corrupting file
        with pytest.raises(ToolExecutionFailed, match="PATCH_TARGET_NOT_FOUND"):
            await executor.execute(
                CallId("c3"),
                "fs",
                "patch",
                {"path": "src/index.html", "old_text": "NON_EXISTENT", "new_text": "X"},
            )

        # 4. Verify list_dir shows 'src' but hides '.git' and '.env'
        l_res = json.loads(await executor.execute(CallId("c4"), "fs", "list_dir", {"path": "."}))
        names = [e["name"] for e in l_res["entries"]]
        assert "src" in names
        assert ".git" not in names
        assert ".env" not in names

        # 5. Malicious MCP write_file calls (.git/hooks, .env, ../escape) are blocked
        for hostile_target in (".git/hooks/pre-commit", ".env", "../escaped.txt"):
            with pytest.raises(ToolExecutionFailed, match="SECURITY_DENIED"):
                await executor.execute(
                    CallId("c_hostile"),
                    "fs",
                    "write_file",
                    {"path": hostile_target, "content": "exploit"},
                )
    finally:
        await session.close()