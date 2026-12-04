import json
from pathlib import Path
import zipfile
import pytest

from agent_runtime.cli.main import main as cli_main
from agent_runtime.packaging.bundle import (
    BundleSecurityError,
    export_pipeline_bundle,
    import_pipeline_bundle,
)


def _create_sample_project(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    schemas_dir = base / "schemas"
    schemas_dir.mkdir(exist_ok=True)
    (schemas_dir / "out.json").write_text(
        json.dumps({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}),
        encoding="utf-8",
    )

    skills_dir = base / "skills" / "clean_arch"
    skills_dir.mkdir(parents=True, exist_ok=True)
    (skills_dir / "SKILL.md").write_text("# Clean Architecture\nUse strict layers.\n", encoding="utf-8")

    pipe_file = base / "pipeline.json"
    pipe_file.write_text(
        json.dumps({
            "schema_version": 1,
            "pipeline": {"id": "demo_bundle", "name": "Demo Bundle Pipeline", "version": 1},
            "default_llm_profile": "def",
            "llm_profiles": {
                "def": {"provider": "groq", "model": "qwen/qwen3.8-27b", "credentials_ref": "groq_ref"}
            },
            "agents": [
                {
                    "id": "ag1",
                    "profile": "architect",
                    "skills": ["clean_arch"],
                    "allowed_tools": [{"tool": "fs", "operations": ["read"]}],
                }
            ],
            "nodes": [
                {"id": "inp", "type": "input"},
                {
                    "id": "work",
                    "type": "agent",
                    "agent_id": "ag1",
                    "output_schema": {"$ref": "schemas/out.json"},
                },
                {"id": "out", "type": "output"},
            ],
            "edges": [
                {"from": "inp", "to": "work"},
                {"from": "work", "to": "out"},
            ],
        }),
        encoding="utf-8",
    )
    return pipe_file


def test_bundle_export_and_import_roundtrip_via_cli(tmp_path: Path, capsys):
    proj_dir = tmp_path / "src_proj"
    pipe_file = _create_sample_project(proj_dir)
    zip_out = tmp_path / "demo_bundle.zip"
    rt_home = tmp_path / "rt_home"

    # 1. Export via CLI
    rc_exp = cli_main([
        "--runtime-home", str(rt_home),
        "pipeline", "export", str(pipe_file),
        "-o", str(zip_out),
    ])
    assert rc_exp == 0
    exp_data = json.loads(capsys.readouterr().out)
    assert exp_data["bundle_id"] == "demo_bundle"
    assert zip_out.is_file()

    # 2. Import into new directory via CLI
    target_dir = tmp_path / "imported_proj"
    rc_imp = cli_main([
        "--runtime-home", str(rt_home),
        "pipeline", "import", str(zip_out),
        "--target-dir", str(target_dir),
    ])
    assert rc_imp == 0
    imp_data = json.loads(capsys.readouterr().out)
    assert imp_data["bundle_id"] == "demo_bundle"
    assert imp_data["required_skills"] == ["clean_arch"]
    assert imp_data["required_tools"] == [{"slug": "fs", "operations": ["read"]}]

    # Verify skill auto-installed at runtime_home/skills/clean_arch/SKILL.md
    assert (rt_home / "skills" / "clean_arch" / "SKILL.md").is_file()


def test_bundle_import_rejects_tampered_hash_and_path_traversal(tmp_path: Path):
    proj_dir = tmp_path / "src_proj"
    pipe_file = _create_sample_project(proj_dir)
    good_zip = tmp_path / "good.zip"
    export_pipeline_bundle(pipe_file, good_zip)

    # 1. Tampered pipeline.json without updating manifest.json -> SHA-256 mismatch
    tampered_zip = tmp_path / "tampered.zip"
    with zipfile.ZipFile(good_zip, "r") as zin, zipfile.ZipFile(tampered_zip, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "pipeline.json":
                data = data + b"\n"
            zout.writestr(item, data)

    with pytest.raises(BundleSecurityError, match="SHA-256 hash mismatch"):
        import_pipeline_bundle(tampered_zip, tmp_path / "out1")

    # 2. Path traversal attempt (../evil.json) or embedded .py script
    traversal_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal_zip, "w") as zf:
        zf.writestr("../evil.json", b"{}")

    with pytest.raises(BundleSecurityError, match="Unsafe path"):
        import_pipeline_bundle(traversal_zip, tmp_path / "out2")


def test_agentctl_data_export_and_purge(tmp_path: Path, capsys):
    rt_home = tmp_path / "rt_home"
    from agent_runtime.common.clock import SystemClock
    from agent_runtime.storage.database import open_storage
    import asyncio

    async def _init_db():
        async with open_storage(rt_home, SystemClock()):
            pass

    asyncio.run(_init_db())

    export_zip = tmp_path / "backup_data.zip"
    rc_exp = cli_main(["--runtime-home", str(rt_home), "data", "export", str(export_zip)])
    assert rc_exp == 0
    assert export_zip.is_file()
    capsys.readouterr()  # Clear stdout buffer after first command

    rc_prg = cli_main(["--runtime-home", str(rt_home), "data", "purge", "--yes"])
    assert rc_prg == 0
    prg_out = json.loads(capsys.readouterr().out)
    assert prg_out["status"] == "purged"