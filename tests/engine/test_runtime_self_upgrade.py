from pathlib import Path
import shutil

import pytest

from agent_runtime.common.project_state import (
    create_git_checkpoint,
    detect_project_manifest,
    get_workspace_git_status_and_diff,
    resolve_runtime_repo_root,
    rollback_workspace_to_ref,
)
from agent_runtime.common.upgrade_skills import (
    build_upgrade_pipeline_spec,
    list_upgrade_packs_dicts,
)
from agent_runtime.validation.loader import load_pipeline_data
from agent_runtime.validation.schema_resolver import SnapshotSchemaResolver


def test_detect_runtime_repo_manifest() -> None:
    repo_root = resolve_runtime_repo_root()
    assert (repo_root / "src" / "agent_runtime").is_dir()

    manifest = detect_project_manifest(repo_root)
    assert manifest.is_runtime_repo is True
    assert "runtime" in manifest.stack
    assert manifest.stack["database"] == "sqlite"
    assert manifest.stack["frontend"] == "react-vite-ts"
    assert "contracts" in manifest.architecture_map
    assert "storage" in manifest.architecture_map
    assert manifest.commands.get("test") == "pytest -q (cwd=.)"


def test_runtime_self_upgrade_pipeline_spec_is_valid() -> None:
    repo_root = resolve_runtime_repo_root()
    manifest = detect_project_manifest(repo_root)
    packs = list_upgrade_packs_dicts(is_runtime=True)
    assert len(packs) == 4

    raw_spec, schemas = build_upgrade_pipeline_spec(
        prompt="Add optional Redis caching layer to agent-runtime",
        manifest=manifest,
        provider="gemini",
        model="gemini-3.8-flash",
        credentials_ref="gemini_key",
        upgrade_pack_id="runtime_add_redis",
    )
    res = load_pipeline_data(raw_spec, resolver=SnapshotSchemaResolver(schemas))
    assert res.ok is True, [e.message for e in res.report.errors]
    assert res.spec is not None
    assert len(res.spec.nodes) == 3  # inp -> runtime_upgrader -> out


@pytest.mark.skipif(shutil.which("git") is None and shutil.which("git.exe") is None, reason="git not installed")
def test_git_checkpoint_diff_and_rollback(tmp_path: Path) -> None:
    f = tmp_path / "module.py"
    f.write_text("v = 1\n", encoding="utf-8")

    cp = create_git_checkpoint(tmp_path, "pre-upgrade checkpoint")
    assert cp["ok"] is True
    assert cp["committed"] is True

    f.write_text("v = 2\n", encoding="utf-8")
    extra = tmp_path / "untracked.py"
    extra.write_text("x = 99\n", encoding="utf-8")

    info = get_workspace_git_status_and_diff(tmp_path)
    assert info["git_initialized"] is True
    assert "+v = 2" in info["diff"]
    assert len(info["changed_files"]) == 2

    rb = rollback_workspace_to_ref(tmp_path, cp["sha"])
    assert rb["ok"] is True
    assert f.read_text(encoding="utf-8") == "v = 1\n"
    assert not extra.exists()
