from collections.abc import Mapping
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Final, Literal
import zipfile

from pydantic import Field

from agent_runtime.contracts.base import (
    SafeRelativePath,
    Sha256Hex,
    SpecId,
    StrictInt,
    StrictModel,
    UtcDatetime,
    validate_safe_relative_path,
)
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.security.path_jail import is_windows_reserved_device_name
from agent_runtime.storage.migrations import backup_database
from agent_runtime.validation.loader import load_pipeline_file
from agent_runtime.validation.schema_resolver import FileSchemaResolver

MAX_BUNDLE_FILES: Final[int] = 200
MAX_BUNDLE_TOTAL_UNCOMPRESSED_BYTES: Final[int] = 20 * 1024 * 1024  # 20 MB
MAX_BUNDLE_SINGLE_FILE_BYTES: Final[int] = 5 * 1024 * 1024  # 5 MB
MAX_COMPRESSION_RATIO: Final[float] = 100.0


class BundleError(Exception):
    """Base error for bundle packaging or import failures."""


class BundleSecurityError(BundleError):
    """Raised on ZIP security violations (path traversal, zip bomb, hash mismatch)."""


class ManifestFileEntry(StrictModel):
    path: SafeRelativePath
    sha256: Sha256Hex
    size_bytes: StrictInt = Field(ge=0)


class RequiredToolRef(StrictModel):
    slug: SpecId
    operations: tuple[str, ...] = ()


class BundleManifest(StrictModel):
    schema_version: Literal[1] = 1
    bundle_id: SpecId
    name: str
    version: StrictInt = Field(ge=1)
    runtime_format_version: Literal[1] = 1
    created_at: UtcDatetime
    files: Mapping[SafeRelativePath, ManifestFileEntry]
    required_tools: tuple[RequiredToolRef, ...] = ()
    required_skills: tuple[SpecId, ...] = ()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_zip_entry_safety(info: zipfile.ZipInfo) -> str:
    raw_name = info.filename.replace("\\", "/")
    if raw_name.endswith("/"):
        return ""

    try:
        clean_rel = validate_safe_relative_path(raw_name)
    except ValueError as exc:
        raise BundleSecurityError(f"Unsafe path in ZIP archive '{info.filename}': {exc}") from exc

    for part in clean_rel.split("/"):
        if is_windows_reserved_device_name(part):
            raise BundleSecurityError(f"ZIP entry contains Windows reserved device name: '{part}'")
        if part.endswith(".") or part.endswith(" "):
            raise BundleSecurityError(f"ZIP entry segment cannot end with dot or space: '{part}'")

    unix_mode = info.external_attr >> 16
    if (unix_mode & 0o170000) == 0o120000:
        raise BundleSecurityError(f"Symlink entries are forbidden in bundle ZIP: '{clean_rel}'")

    if info.file_size > MAX_BUNDLE_SINGLE_FILE_BYTES:
        raise BundleSecurityError(
            f"File '{clean_rel}' uncompressed size ({info.file_size}B) exceeds limit ({MAX_BUNDLE_SINGLE_FILE_BYTES}B)"
        )

    if info.compress_size > 0 and info.file_size > 65536:
        ratio = info.file_size / info.compress_size
        if ratio > MAX_COMPRESSION_RATIO:
            raise BundleSecurityError(
                f"Suspicious compression ratio ({ratio:.1f}x) in '{clean_rel}' (potential ZIP bomb)"
            )

    return clean_rel


def export_pipeline_bundle(
    pipeline_path: Path | str,
    output_zip_path: Path | str,
    *,
    schema_dir: Path | str | None = None,
    skills_dir: Path | str | None = None,
    runtime_home: Path | str | None = None,
) -> BundleManifest:
    p_path = Path(pipeline_path).resolve()
    eff_schema_dir = Path(schema_dir).resolve() if schema_dir else p_path.parent
    resolver = FileSchemaResolver(eff_schema_dir)

    load_res = load_pipeline_file(p_path, resolver=resolver)
    if not load_res.ok or load_res.spec is None:
        errs = "; ".join(i.message for i in load_res.report.errors)
        raise BundleError(f"Cannot export invalid pipeline '{p_path}': {errs}")

    spec: PipelineSpec = load_res.spec
    files_to_pack: dict[str, bytes] = {}

    pipe_bytes = (
        json.dumps(spec.model_dump(mode="json", by_alias=True), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    files_to_pack["pipeline.json"] = pipe_bytes

    for node in spec.nodes:
        schema_ref = getattr(node, "output_schema", None)
        if schema_ref is not None and schema_ref.ref not in files_to_pack:
            schema_obj = resolver.resolve(schema_ref)
            schema_bytes = (
                json.dumps(dict(schema_obj), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            files_to_pack[schema_ref.ref] = schema_bytes

    req_skills: list[SpecId] = []
    req_tools_map: dict[str, set[str]] = {}

    rt_home = Path(runtime_home).resolve() if runtime_home else None
    sk_base = Path(skills_dir).resolve() if skills_dir else None

    for agent in spec.agents:
        for sk_slug in agent.skills:
            if sk_slug not in req_skills:
                req_skills.append(sk_slug)
            arc_sk_path = f"skills/{sk_slug}/SKILL.md"
            if arc_sk_path not in files_to_pack:
                search_paths: list[Path] = []
                if sk_base:
                    search_paths.extend([sk_base / sk_slug / "SKILL.md", sk_base / f"{sk_slug}.md"])
                if rt_home:
                    search_paths.extend([rt_home / "skills" / sk_slug / "SKILL.md", rt_home / "skills" / f"{sk_slug}.md"])
                search_paths.extend([
                    p_path.parent / "skills" / sk_slug / "SKILL.md",
                    p_path.parent / ".agent_memory" / "skills" / f"{sk_slug}.md",
                ])
                for cand in search_paths:
                    if cand.is_file():
                        files_to_pack[arc_sk_path] = cand.read_bytes().replace(b"\r\n", b"\n")
                        break

        for at in agent.allowed_tools:
            ops_set = req_tools_map.setdefault(at.tool, set())
            ops_set.update(at.operations)

    readme_text = (
        f"# Pipeline Bundle: {spec.pipeline.name} (`{spec.pipeline.id}` v{spec.pipeline.version})\n\n"
        f"- Exported by Agent Runtime Bundle Packager (schema_version=1)\n"
        f"- Nodes: {len(spec.nodes)} | Agents: {len(spec.agents)}\n"
    )
    files_to_pack["README.md"] = readme_text.encode("utf-8")

    manifest_entries: dict[str, ManifestFileEntry] = {}
    for rel_path, raw_bytes in sorted(files_to_pack.items()):
        manifest_entries[rel_path] = ManifestFileEntry(
            path=rel_path,
            sha256=_sha256_bytes(raw_bytes),
            size_bytes=len(raw_bytes),
        )

    required_tools = tuple(
        RequiredToolRef(slug=SpecId(t_slug), operations=tuple(sorted(ops)))
        for t_slug, ops in sorted(req_tools_map.items())
    )

    manifest = BundleManifest(
        schema_version=1,
        bundle_id=spec.pipeline.id,
        name=spec.pipeline.name,
        version=spec.pipeline.version,
        runtime_format_version=1,
        created_at=datetime.now(UTC),
        files=manifest_entries,
        required_tools=required_tools,
        required_skills=tuple(req_skills),
    )
    manifest_bytes = (
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    out_zip = Path(output_zip_path).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        for rel_path, content_bytes in sorted(files_to_pack.items()):
            zf.writestr(rel_path, content_bytes)

    return manifest


def import_pipeline_bundle(
    bundle_zip_path: Path | str,
    target_dir: Path | str,
    *,
    runtime_home: Path | str | None = None,
) -> tuple[PipelineSpec, BundleManifest, Path]:
    zip_path = Path(bundle_zip_path).resolve()
    if not zip_path.is_file():
        raise BundleError(f"Bundle file not found: '{zip_path}'")

    FORBIDDEN_EXTENSIONS = {".py", ".pyc", ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".vbs"}

    with tempfile.TemporaryDirectory(prefix="bundle_import_") as tmp_dir:
        tmp_root = Path(tmp_dir).resolve()

        try:
            with zipfile.ZipFile(zip_path, mode="r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_BUNDLE_FILES:
                    raise BundleSecurityError(
                        f"Bundle contains too many entries ({len(infos)} > {MAX_BUNDLE_FILES})"
                    )

                total_uncompressed = 0
                extracted_files: dict[str, bytes] = {}

                for info in infos:
                    clean_rel = _validate_zip_entry_safety(info)
                    if not clean_rel:
                        continue

                    ext = Path(clean_rel).suffix.lower()
                    if ext in FORBIDDEN_EXTENSIONS:
                        raise BundleSecurityError(
                            f"Executable or script file '{clean_rel}' is strictly forbidden inside declarative bundle"
                        )

                    total_uncompressed += info.file_size
                    if total_uncompressed > MAX_BUNDLE_TOTAL_UNCOMPRESSED_BYTES:
                        raise BundleSecurityError(
                            f"Total uncompressed bundle size exceeds limit of {MAX_BUNDLE_TOTAL_UNCOMPRESSED_BYTES} bytes"
                        )

                    raw_data = zf.read(info.filename)
                    if len(raw_data) > MAX_BUNDLE_SINGLE_FILE_BYTES:
                        raise BundleSecurityError(f"File '{clean_rel}' exceeds maximum size limit")

                    extracted_files[clean_rel] = raw_data
        except zipfile.BadZipFile as exc:
            raise BundleError(f"Corrupted ZIP archive '{zip_path}': {exc}") from exc

        # Support importing ConfigBundle ZIP directly from platform backend (agent.json + skills/*/SKILL.md)
        if "agent.json" in extracted_files and "pipeline.json" not in extracted_files:
            try:
                agent_manifest = json.loads(extracted_files["agent.json"].decode("utf-8"))
            except Exception as exc:
                raise BundleError(f"Invalid 'agent.json' in platform bundle: {exc}") from exc

            raw_bundle_name = str(agent_manifest.get("bundle", {}).get("name", "platform_bundle"))
            safe_slug = "".join(c if c.isalnum() or c in "_-" else "_" for c in raw_bundle_name.lower()).strip("_")
            if not safe_slug or not safe_slug[0].isalpha():
                safe_slug = f"bundle_{safe_slug or 'imported'}"
            safe_slug = safe_slug[:64]

            skill_slug_by_id: dict[int, str] = {}
            all_skill_slugs: list[str] = []

            for sk_item in agent_manifest.get("skills", []):
                sk_dir = str(sk_item.get("dir", "")).strip()
                sk_path = str(sk_item.get("path", f"skills/{sk_dir}/SKILL.md"))
                if sk_path not in extracted_files:
                    raise BundleSecurityError(f"Platform bundle missing skill file '{sk_path}' declared in agent.json")
                safe_sk_slug = "".join(c if c.isalnum() or c in "_-" else "_" for c in sk_dir).strip("_")
                if not safe_sk_slug or not safe_sk_slug[0].isalpha():
                    safe_sk_slug = f"sk_{safe_sk_slug or 'item'}"
                safe_sk_slug = safe_sk_slug[:64]
                if safe_sk_slug not in all_skill_slugs:
                    all_skill_slugs.append(safe_sk_slug)
                if isinstance(sk_item.get("id"), int):
                    skill_slug_by_id[int(sk_item["id"])] = safe_sk_slug

            default_schema_bytes = (
                json.dumps(
                    {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                        "required": ["status", "summary"],
                    },
                    indent=2,
                )
                + "\n"
            ).encode("utf-8")
            extracted_files["schemas/default_output.json"] = default_schema_bytes

            raw_profiles = agent_manifest.get("agent_profiles") or [
                agent_manifest.get("agent_profile", {"id": 1, "name": "assistant"})
            ]
            profile_claimed_ids = {
                int(sid)
                for p in raw_profiles
                for sid in (p.get("skill_ids") or [])
                if isinstance(sid, int)
            }
            extra_bundle_skills = [
                slug for sid, slug in skill_slug_by_id.items() if sid not in profile_claimed_ids
            ]

            agents_list = []
            nodes_list: list[dict] = [{"id": "inp", "type": "input"}]
            edges_list: list[dict] = []
            prev_node_id = "inp"

            for idx, prof_obj in enumerate(raw_profiles, start=1):
                raw_prof_name = str(prof_obj.get("name", f"agent_{idx}"))
                safe_prof = "".join(c if c.isalnum() or c in "_-" else "_" for c in raw_prof_name.lower()).strip("_")
                if not safe_prof or not safe_prof[0].isalpha():
                    safe_prof = f"prof_{safe_prof or idx}"
                safe_prof = safe_prof[:50]

                ag_id = f"{safe_prof}_{idx}"[:64] if len(raw_profiles) > 1 else "main_agent"
                node_id = f"step_{safe_prof}_{idx}"[:64] if len(raw_profiles) > 1 else "agent_step"

                if "skill_ids" in prof_obj and isinstance(prof_obj["skill_ids"], list):
                    own_skills = [
                        skill_slug_by_id[int(sid)]
                        for sid in prof_obj["skill_ids"]
                        if isinstance(sid, int) and int(sid) in skill_slug_by_id
                    ]
                    agent_skills = list(dict.fromkeys(own_skills + extra_bundle_skills))
                else:
                    agent_skills = list(all_skill_slugs)

                agents_list.append({
                    "id": ag_id,
                    "profile": safe_prof,
                    "role_instructions": str(prof_obj.get("description", ""))[:2000],
                    "skills": agent_skills,
                })
                nodes_list.append({
                    "id": node_id,
                    "type": "agent",
                    "agent_id": ag_id,
                    "output_schema": {"$ref": "schemas/default_output.json"},
                })
                edges_list.append({"from": prev_node_id, "to": node_id})
                prev_node_id = node_id

            nodes_list.append({"id": "out", "type": "output"})
            edges_list.append({"from": prev_node_id, "to": "out"})

            synthesized_spec = {
                "schema_version": 1,
                "pipeline": {
                    "id": safe_slug,
                    "name": raw_bundle_name[:200],
                    "version": 1,
                },
                "default_llm_profile": "default",
                "llm_profiles": {
                    "default": {
                        "provider": "groq",
                        "model": "qwen/qwen3.8-27b",
                        "credentials_ref": "default_key",
                    }
                },
                "agents": agents_list,
                "nodes": nodes_list,
                "edges": edges_list,
            }
            extracted_files["pipeline.json"] = (
                json.dumps(synthesized_spec, indent=2, ensure_ascii=False) + "\n"
            ).encode("utf-8")

            synth_entries = {
                rel_p: ManifestFileEntry(
                    path=rel_p,
                    sha256=_sha256_bytes(b_data),
                    size_bytes=len(b_data),
                ).model_dump(mode="json")
                for rel_p, b_data in sorted(extracted_files.items())
            }
            synth_manifest = {
                "schema_version": 1,
                "bundle_id": safe_slug,
                "name": raw_bundle_name[:200],
                "version": 1,
                "runtime_format_version": 1,
                "created_at": datetime.now(UTC).isoformat(),
                "files": synth_entries,
                "required_tools": [],
                "required_skills": all_skill_slugs,
            }
            extracted_files["manifest.json"] = (
                json.dumps(synth_manifest, indent=2, ensure_ascii=False) + "\n"
            ).encode("utf-8")

        if "manifest.json" not in extracted_files:
            raise BundleError("Bundle is missing required 'manifest.json'")
        if "pipeline.json" not in extracted_files:
            raise BundleError("Bundle is missing required 'pipeline.json'")

        try:
            manifest_dict = json.loads(extracted_files["manifest.json"].decode("utf-8"))
            manifest = BundleManifest.model_validate(manifest_dict)
        except Exception as exc:
            raise BundleError(f"Invalid 'manifest.json': {exc}") from exc

        non_manifest_files = {k for k in extracted_files.keys() if k != "manifest.json"}
        declared_files = set(manifest.files.keys())

        extra_undeclared = non_manifest_files - declared_files
        if extra_undeclared:
            raise BundleSecurityError(
                f"Bundle contains undeclared files not listed in manifest.json: {sorted(extra_undeclared)}"
            )

        missing_declared = declared_files - non_manifest_files
        if missing_declared:
            raise BundleSecurityError(
                f"Bundle is missing files declared in manifest.json: {sorted(missing_declared)}"
            )

        for rel_path, entry in manifest.files.items():
            actual_bytes = extracted_files[rel_path]
            actual_hash = _sha256_bytes(actual_bytes)
            if actual_hash != entry.sha256:
                raise BundleSecurityError(
                    f"SHA-256 hash mismatch for '{rel_path}': expected {entry.sha256[:12]}..., got {actual_hash[:12]}..."
                )
            dest_file = tmp_root / rel_path
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(actual_bytes)

        (tmp_root / "manifest.json").write_bytes(extracted_files["manifest.json"])

        resolver = FileSchemaResolver(tmp_root)
        load_res = load_pipeline_file(tmp_root / "pipeline.json", resolver=resolver)
        if not load_res.ok or load_res.spec is None:
            errs = "; ".join(i.message for i in load_res.report.errors)
            raise BundleError(f"Imported pipeline validation failed: {errs}")

        final_dir = Path(target_dir).resolve()
        final_dir.mkdir(parents=True, exist_ok=True)
        for rel_path, content_bytes in extracted_files.items():
            out_f = final_dir / rel_path
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_f.write_bytes(content_bytes)

        if runtime_home is not None:
            rt_skills_dir = Path(runtime_home).resolve() / "skills"
            for rel_path, content_bytes in extracted_files.items():
                if rel_path.startswith("skills/") and rel_path.endswith(".md"):
                    rel_inside_skills = rel_path[len("skills/") :]
                    dest_sk = rt_skills_dir / rel_inside_skills
                    dest_sk.parent.mkdir(parents=True, exist_ok=True)
                    dest_sk.write_bytes(content_bytes)

        return load_res.spec, manifest, final_dir / "pipeline.json"


def export_runtime_data(runtime_home: Path | str, output_zip_path: Path | str) -> Path:
    home = Path(runtime_home).resolve()
    out_zip = Path(output_zip_path).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rt_data_export_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_src = home / "runtime.db"

        with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            if db_src.is_file():
                snap_db = tmp_path / "runtime.db"
                src_conn = sqlite3.connect(str(db_src))
                try:
                    backup_database(src_conn, snap_db)
                finally:
                    src_conn.close()
                zf.write(snap_db, arcname="runtime.db")

            for sub_name in ("mcp_servers.json", "secrets_index.json"):
                f_path = home / sub_name
                if f_path.is_file():
                    zf.write(f_path, arcname=sub_name)

            for folder_name in ("pipelines", "skills", "runs", "memory"):
                folder_path = home / folder_name
                if folder_path.is_dir():
                    for item in sorted(folder_path.rglob("*")):
                        if item.is_file():
                            arc = item.relative_to(home).as_posix()
                            zf.write(item, arcname=arc)

    return out_zip


def purge_runtime_data(runtime_home: Path | str) -> dict[str, int]:
    home = Path(runtime_home).resolve()
    db_path = home / "runtime.db"
    purged_runs = 0

    if db_path.is_file():
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA foreign_keys = OFF;")
            cursor = conn.execute("SELECT COUNT(*) FROM runs;")
            purged_runs = cursor.fetchone()[0]
            for tbl in (
                "events",
                "payloads",
                "artifacts",
                "tool_calls",
                "edge_traversals",
                "node_executions",
                "runs",
                "spec_snapshots",
                "project_episodes",
                "learned_skills",
            ):
                try:
                    conn.execute(f"DELETE FROM {tbl};")
                except sqlite3.OperationalError:
                    pass
            conn.commit()
            conn.execute("VACUUM;")
        finally:
            conn.close()

    removed_dirs = 0
    for folder_name in ("runs", "exports", "pipelines"):
        d = home / folder_name
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            removed_dirs += 1

    return {"purged_runs": purged_runs, "removed_directories": removed_dirs}