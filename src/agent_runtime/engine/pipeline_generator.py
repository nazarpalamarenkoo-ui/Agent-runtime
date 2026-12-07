import asyncio
from collections.abc import Mapping, Sequence
import json
import logging
from pathlib import Path
import re
from typing import Any

from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.agent import LLMProfile
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.engine.executors.factory import AdapterFactory, DEFAULT_PROVIDER_BASE_URLS
from agent_runtime.harness.react import extract_json_payload
from agent_runtime.llm.contracts import ChatMessage, LLMRequest
from agent_runtime.mcp.contracts import BUILTIN_MCP_DOCS
from agent_runtime.validation.json_io import loads_strict
from agent_runtime.validation.pipeline_validator import validate_pipeline

logger = logging.getLogger(__name__)

_PROVIDER_REQUIRED_HOST: dict[str, str] = {
    "groq": "groq.com",
    "gemini": "googleapis.com",
    "google": "googleapis.com",
    "openai": "openai.com",
    "openrouter": "openrouter.ai",
    "mistral": "mistral.ai",
    "cerebras": "cerebras.ai",
    "xai": "x.ai",
    "grok": "x.ai",
}


def _detect_real_provider_from_secret(raw_secret: str) -> str | None:
    s = raw_secret.strip()
    if s.startswith("gsk_"):
        return "groq"
    if s.startswith("AIza"):
        return "gemini"
    if s.startswith("sk-or-"):
        return "openrouter"
    if s.startswith("sk-ant-"):
        return "anthropic"
    if s.startswith("csk-"):
        return "cerebras"
    if s.startswith("xai-"):
        return "grok"
    return None


def _discover_verified_profiles(
    runtime_home: Path | None,
    secret_store: SecretStore | None,
    model_presets: Sequence[Any],
    selected_provider: str,
    selected_model: str,
) -> dict[str, dict[str, Any]]:
    idx_data: dict[str, list[str]] = {}
    if runtime_home is not None and (runtime_home / "secrets_index.json").is_file():
        try:
            idx_data = json.loads((runtime_home / "secrets_index.json").read_text(encoding="utf-8"))
        except Exception:
            idx_data = {}

    verified_provider_creds: dict[str, str] = {}
    for c_ref, hosts in idx_data.items():
        entry = secret_store.get_secret(c_ref) if secret_store is not None else None
        if secret_store is not None and entry is None:
            continue
        raw_val = entry.secret.get_secret_value() if entry is not None else ""
        real_prov = _detect_real_provider_from_secret(raw_val)
        if real_prov:
            verified_provider_creds.setdefault(real_prov, c_ref)
            if real_prov == "gemini":
                verified_provider_creds.setdefault("google", c_ref)
        else:
            c_low = c_ref.lower()
            if "gemini" in c_low or "google" in c_low:
                verified_provider_creds.setdefault("gemini", c_ref)
            elif "groq" in c_low:
                verified_provider_creds.setdefault("groq", c_ref)
            elif len(hosts) <= 2:
                for prov, host_sub in _PROVIDER_REQUIRED_HOST.items():
                    if any(host_sub in h.lower() for h in hosts):
                        verified_provider_creds.setdefault(prov, c_ref)

    profiles: dict[str, dict[str, Any]] = {}

    if selected_provider and selected_model:
        p_low = selected_provider.lower().strip()
        cred = verified_provider_creds.get(p_low) or ("ollama_local" if p_low == "ollama" else None)
        if cred:
            key = re.sub(r"[^a-zA-Z0-9_-]", "_", f"llm_{p_low}_{selected_model.split('/')[-1]}")[:40]
            profiles[key] = {
                "provider": p_low,
                "model": selected_model.strip(),
                "credentials_ref": cred,
                "context_window": 65536 if p_low in ("gemini", "google") else 32768,
                "reserved_response_tokens": 4096,
            }

    if "gemini" in verified_provider_creds:
        gem_cred = verified_provider_creds["gemini"]
        profiles.setdefault("llm_gemini_pro", {
            "provider": "gemini",
            "model": "gemini-3.1-pro-preview",
            "credentials_ref": gem_cred,
            "context_window": 65536,
            "reserved_response_tokens": 4096,
        })
        profiles.setdefault("llm_gemini_flash", {
            "provider": "gemini",
            "model": "gemini-3.8-flash",
            "credentials_ref": gem_cred,
            "context_window": 65536,
            "reserved_response_tokens": 4096,
        })

    if "groq" in verified_provider_creds:
        g_cred = verified_provider_creds["groq"]
        profiles.setdefault("llm_groq_120b", {
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "credentials_ref": g_cred,
            "context_window": 13500,
            "reserved_response_tokens": 1500,
        })
        profiles.setdefault("llm_groq_qwen", {
            "provider": "groq",
            "model": "qwen/qwen3.8-27b",
            "credentials_ref": g_cred,
            "context_window": 13500,
            "reserved_response_tokens": 1500,
        })

    return profiles


_BLUEPRINT_ARCHITECT_SYSTEM_PROMPT = """You are a Pragmatic Systems Architect & Pipeline Blueprint Compiler.
Analyze the user's request, the existing workspace, and available MCP tools. Design the smallest plan that can fully deliver the request; use as many cohesive phases as needed, and avoid splitting work without a dependency or ownership reason.

DESIGN RULES:
- Respect explicit requirements and existing repository conventions first. Inspect the workspace evidence when supplied; do not replace a working stack or layout without a user requirement.
- Infer a stack only when the request leaves it open; state that inference in the plan summary/responsibilities. Do not add frameworks, databases, migrations, services, or infrastructure without a task need.
- Group related files into implementation phases with one clear outcome and role. Add separate setup, review, or verification phases only when they contribute useful work.
- Assign `recommended_tools` from the catalog according to what each phase must do. Include `fs` for repository work. Add `web` when a phase changes a browser-facing app and needs to launch/inspect it; use other tools only when their operations fit the role. Never request unavailable tools.
- For browser-facing changes, plan a real local preview and inspect rendered DOM plus console/network errors when the web catalog provides those operations.
- Include concrete verification that fits the chosen stack and available commands. Do not prescribe unrelated test runners or commands.
- Set `depends_on` only for actual prerequisites. Phases with disjoint files may run independently.

Respond STRICTLY with raw valid JSON in this exact structure:
{
  "pipeline_id": "<descriptive_snake_case_id>",
  "pipeline_name": "<Human Readable Title>",
  "phases": [
    {
      "phase_id": "<short_snake_case_phase_slug>",
      "phase_title": "<Phase Title>",
      "role_profile": "<specialist_role_slug>",
      "recommended_tools": ["fs"],
      "depends_on": ["<phase_id>"],
      "files": [
        {
          "path": "<relative/file/path.ext>",
      "responsibility": "<Specific purpose, behavior, and relevant interfaces for this file>"
        }
      ]
    }
  ]
}"""


def _extract_relevant_prompt_sections(
    user_prompt: str,
    target_context: str,
    max_chars: int = 5000,
) -> str:
    raw_sections = re.split(r"(?=\n#{1,3}\s+)", "\n" + user_prompt.strip())
    sections = [s.strip() for s in raw_sections if s.strip()]
    if len(sections) <= 1:
        return user_prompt.strip()[:max_chars]

    keywords = {w.lower() for w in re.findall(r"[a-zA-Zа-яА-ЯіїєґІЇЄҐ]{4,}", target_context)}
    scored: list[tuple[int, int, str]] = []
    for idx, sec in enumerate(sections):
        sec_low = sec.lower()
        score = sum(1 for kw in keywords if kw in sec_low)
        scored.append((score, idx, sec))

    top_sections = sorted(scored, key=lambda x: (-x[0], x[1]))
    selected_indices: list[int] = []
    total_len = 0
    for _, idx, sec in top_sections:
        if total_len + len(sec) + 2 <= max_chars:
            selected_indices.append(idx)
            total_len += len(sec) + 2

    selected_indices.sort()
    return "\n\n".join(sections[i] for i in selected_indices)


def _preflight_blueprint_stacks(
    blueprint: Mapping[str, Any],
    user_prompt: str,
    workspace_dir: Path | None,
) -> dict[str, Any]:
    """Repair a blueprint that omitted an explicitly requested app stack."""
    repaired = dict(blueprint)
    phases = []
    for phase in blueprint.get("phases", []):
        if isinstance(phase, Mapping):
            copied = dict(phase)
            copied["files"] = list(phase.get("files") or [])
            phases.append(copied)
    files = [
        str(item.get("path", "")).replace("\\", "/").lstrip("./")
        for phase in phases
        for item in (phase.get("files") or [])
        if isinstance(item, Mapping) and isinstance(item.get("path"), str)
    ]
    prompt_low = user_prompt.lower()
    explicit_other_backend = any(
        term in prompt_low for term in ("node.js backend", "golang", "rust backend", "java backend", ".net backend")
    )
    backend_requested = any(
        term in prompt_low
        for term in ("python backend", "backend на python", "бекенд на python", "fastapi", "django", "flask", "uv init")
    ) or (
        not explicit_other_backend
        and any(term in prompt_low for term in ("backend", "бекенд"))
        and (
            any(term in prompt_low for term in ("api", "service", "сервіс", "сервер"))
            or "python" in prompt_low
        )
    )
    frontend_requested = any(
        term in prompt_low
        for term in (
            "frontend", "front-end", "фронтенд", "фронт", "react", "vite", "next.js", "vue", "svelte",
            "angular", "typescript", "javascript", "web app", "dashboard", "landing page",
            "веб-додаток", "інтерфейс", "дашборд",
        )
    )

    def append_phase_file(path: str, responsibility: str, phase_hint: str) -> None:
        target_phase = next(
            (ph for ph in phases if phase_hint in f"{ph.get('phase_id', '')} {ph.get('phase_title', '')}".lower()),
            None,
        )
        if target_phase is None:
            target_phase = {
                "phase_id": f"preflight_{phase_hint}",
                "phase_title": f"Preflight {phase_hint} scaffold",
                "role_profile": f"{phase_hint}_engineer",
                "recommended_tools": ["fs"],
                "files": [],
            }
            phases.append(target_phase)
        target_phase.setdefault("files", []).append({"path": path, "responsibility": responsibility})
        files.append(path)

    python_sources = [p for p in files if p.lower().endswith(".py")]
    existing_python_root = None
    if workspace_dir:
        for root, names in (
            ("backend", ("backend/pyproject.toml", "backend/requirements.txt")),
            (".", ("pyproject.toml", "requirements.txt")),
        ):
            if any((workspace_dir / rel).is_file() for rel in names):
                existing_python_root = root
                break
    if backend_requested and not python_sources:
        py_source_root = existing_python_root or "backend"
        py_source_path = (
            f"{py_source_root}/src/backend/main.py"
            if py_source_root == "backend"
            else "src/main.py"
        )
        append_phase_file(
            py_source_path,
            "Runnable Python backend entrypoint implementing the API/service requested by the user.",
            "backend",
        )

    frontend_sources = [
        p for p in files
        if p.lower().endswith((".ts", ".tsx", ".js", ".jsx")) and not p.lower().startswith("backend/")
    ]
    existing_package_roots = []
    if workspace_dir:
        for rel in ("frontend/package.json", "ui/package.json", "client/package.json", "web/package.json", "package.json"):
            if (workspace_dir / rel).is_file():
                existing_package_roots.append(rel.rsplit("/", 1)[0] if "/" in rel else ".")
    if frontend_requested and not frontend_sources:
        planned_roots = {p.split("/", 1)[0].lower() for p in files if "/" in p and p.lower().endswith((".html", ".css"))}
        root = next(iter(planned_roots)) if len(planned_roots) == 1 else (
            existing_package_roots[0] if len(existing_package_roots) == 1 else "frontend"
        )
        if any(p.lower().endswith((".html", ".css")) for p in files):
            source_rel = "src/main.js"
        elif any(term in prompt_low for term in ("vue",)):
            source_rel = "src/App.vue"
        elif any(term in prompt_low for term in ("svelte",)):
            source_rel = "src/App.svelte"
        elif any(term in prompt_low for term in ("angular",)):
            source_rel = "src/app/app.component.ts"
        elif any(term in prompt_low for term in ("typescript", "react", "vite")):
            source_rel = "src/App.tsx"
        else:
            source_rel = "src/main.js"
        source_path = f"{root}/{source_rel}" if root != "." else source_rel
        append_phase_file(
            source_path,
            "Frontend application entry component implementing the UI and interactions requested by the user.",
            "frontend",
        )

    repaired["phases"] = phases
    return repaired


def _phase_dependency_groups(raw_phases: Sequence[Any]) -> list[list[int]]:
    entries: list[tuple[int, str, Mapping[str, Any]]] = []
    for idx, phase in enumerate(raw_phases):
        if not isinstance(phase, Mapping):
            continue
        phase_id = re.sub(
            r"[^a-zA-Z0-9_-]", "_", str(phase.get("phase_id") or f"phase_{idx + 1}")
        ).strip("_")[:28] or f"phase_{idx + 1}"
        entries.append((idx, phase_id, phase))
    id_to_idx = {phase_id: idx for idx, phase_id, _ in entries}
    if len(id_to_idx) != len(entries):
        raise ValueError("Blueprint contains duplicate phase_id values; phase dependencies would be ambiguous.")

    all_legacy = not any("depends_on" in phase for _, _, phase in entries)
    deps: dict[int, set[int]] = {}
    previous_idx: int | None = None
    for idx, phase_id, phase in entries:
        raw_deps = phase.get("depends_on")
        if all_legacy or "depends_on" not in phase:
            dep_indices = [previous_idx] if previous_idx is not None else []
        elif isinstance(raw_deps, list):
            dep_indices = []
            for dep_id in raw_deps:
                clean_dep = str(dep_id)
                if clean_dep not in id_to_idx:
                    raise ValueError(f"Phase '{phase_id}' depends on unknown phase '{clean_dep}'.")
                dep_index = id_to_idx[clean_dep]
                if dep_index == idx:
                    raise ValueError(f"Phase '{phase_id}' cannot depend on itself.")
                dep_indices.append(dep_index)
        else:
            raise ValueError(f"Phase '{phase_id}' depends_on must be a list of phase IDs.")
        deps[idx] = {dep for dep in dep_indices if dep != idx}
        previous_idx = idx

    owners: dict[str, int] = {}
    for idx, _, phase in entries:
        phase_files = phase.get("files") or []
        for file_obj in phase_files:
            if not isinstance(file_obj, Mapping) or not isinstance(file_obj.get("path"), str):
                continue
            path = file_obj["path"].replace("\\", "/").lstrip("./").lower()
            owner = owners.get(path)
            if owner is not None and owner != idx:
                deps[idx].add(owner)
            owners[path] = idx

    groups: list[list[int]] = []
    remaining = set(deps)
    complete: set[int] = set()
    while remaining:
        ready = sorted(idx for idx in remaining if deps[idx].issubset(complete))
        if not ready:
            raise ValueError("Blueprint phase dependencies contain a cycle.")
        groups.append(ready)
        complete.update(ready)
        remaining.difference_update(ready)
    return groups


def _compile_blueprint_to_pipeline_spec(
    blueprint: Mapping[str, Any],
    profiles: dict[str, dict[str, Any]],
    available_tools: Mapping[str, Sequence[str]],
    available_skills: Sequence[str],
    user_prompt: str,
    workspace_dir: Path | None = None,
    max_files_per_node: int = 4,
) -> dict[str, Any]:
    default_prof = next(iter(profiles.keys()))
    all_prof_keys = list(profiles.keys())

    raw_pid = str(blueprint.get("pipeline_id") or "generated_pipeline")
    clean_pid = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_pid).strip("_")[:50] or "generated_pipeline"
    if not clean_pid[0].isalpha():
        clean_pid = f"p_{clean_pid}"
    pipe_name = str(blueprint.get("pipeline_name") or clean_pid)[:180]

    raw_phases = blueprint.get("phases")
    if not isinstance(raw_phases, list) or not raw_phases:
        raise ValueError("Blueprint contains no phases.")

    all_blueprint_files: list[str] = ["contract.json", "architecture.md", "PROJECT_STATUS.md"]
    for ph in raw_phases:
        if not isinstance(ph, Mapping):
            continue
        for f_obj in (ph.get("files") or []):
            if isinstance(f_obj, Mapping) and isinstance(f_obj.get("path"), str):
                clean_p = f_obj["path"].strip().replace("\\", "/").lstrip("./")
                if clean_p and clean_p not in all_blueprint_files:
                    all_blueprint_files.append(clean_p)

    python_sources = [p for p in all_blueprint_files if p.lower().endswith(".py")]
    python_project_files = [
        p for p in all_blueprint_files
        if p.lower().endswith(("pyproject.toml", "requirements.txt"))
    ]
    python_paths = python_sources + python_project_files
    python_root = "backend" if any(p.lower().startswith("backend/") for p in python_paths) else "."
    python_manifest_path = f"{python_root}/pyproject.toml" if python_root != "." else "pyproject.toml"
    needs_uv_setup = bool(python_paths)
    if needs_uv_setup and python_manifest_path not in all_blueprint_files:
        all_blueprint_files.append(python_manifest_path)

    frontend_files = [
        p for p in all_blueprint_files
        if p.lower().endswith((".ts", ".tsx", ".js", ".jsx"))
        and not p.lower().startswith("backend/")
    ]
    planned_package_paths = [
        p for p in all_blueprint_files
        if p.lower().endswith("package.json") and not p.lower().startswith("backend/")
    ]
    source_roots = {p.split("/", 1)[0].lower() for p in frontend_files if "/" in p}
    if planned_package_paths:
        package_json_path = planned_package_paths[0]
        frontend_root = package_json_path.rsplit("/", 1)[0] if "/" in package_json_path else "."
    elif "frontend" in source_roots:
        frontend_root = "frontend"
        package_json_path = "frontend/package.json"
    elif len(source_roots) == 1 and next(iter(source_roots)) in {"ui", "client", "web"}:
        frontend_root = next(iter(source_roots))
        package_json_path = f"{frontend_root}/package.json"
    else:
        frontend_root = "."
        package_json_path = "package.json"
    needs_frontend_setup = bool(frontend_files or planned_package_paths)
    if needs_frontend_setup and package_json_path not in all_blueprint_files:
        all_blueprint_files.append(package_json_path)

    agents_list: list[dict[str, Any]] = []
    agent_nodes_map: dict[str, dict[str, Any]] = {}
    used_node_ids: set[str] = {"inp", "out"}

    def _alloc_id(raw_name: str, prefix: str = "node") -> str:
        clean = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_name).strip("_")[:44]
        if not clean or not clean[0].isalpha():
            clean = f"{prefix}_{clean or '1'}"
        base = clean
        cnt = 2
        while clean in used_node_ids:
            clean = f"{base}_{cnt}"
            cnt += 1
        used_node_ids.add(clean)
        return clean

    def _create_agent_and_node(
        *,
        node_id_hint: str,
        profile_hint: str,
        file_specs: list[dict[str, str]],
        phase_title: str,
        req_tools: list[str],
        is_planner: bool = False,
    ) -> str:
        nid = _alloc_id(node_id_hint, "node")
        ag_id = f"ag_{nid}"[:55]
        prof_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", profile_hint).strip("_")[:48] or nid

        eff_tools = [t for t in req_tools if t in available_tools]
        if "fs" in available_tools and "fs" not in eff_tools:
            eff_tools.insert(0, "fs")

        allowed_tools = [
            {"tool": t_slug, "operations": list(available_tools[t_slug])}
            for t_slug in dict.fromkeys(eff_tools)
        ]

        file_paths = [f["path"] for f in file_specs]
        files_quoted = ", ".join(f"'{p}'" for p in file_paths)
        files_list_str = "[" + ", ".join(f"'{p}'" for p in file_paths) + "]"

        per_file_lines = "\n".join(
            f"- `{f['path']}`: {f['responsibility']}" for f in file_specs
        )
        search_context = f"{phase_title} {nid} {per_file_lines}"
        relevant_prompt_part = _extract_relevant_prompt_sections(user_prompt, search_context, max_chars=5000)

        uses_uv = any(p.lower().endswith(".py") for p in file_paths) or python_manifest_path in file_paths
        prompt_low = user_prompt.lower()
        needs_alembic = any("alembic" in p.lower() for p in file_paths) or any(
            kw in prompt_low for kw in ("postgres", "postgresql", "mysql", "mariadb", "alembic")
        )
        has_router_file = any(
            ("/api/" in f"/{p.lower()}" or "/routers/" in f"/{p.lower()}")
            and Path(p).name.lower() not in ("__init__.py", "deps.py")
            for p in file_paths
        )
        has_test_file = any("test_" in p.lower() and p.endswith(".py") for p in file_paths)
        has_ts_code = any(p.lower().endswith((".ts", ".tsx")) for p in file_paths)
        has_frontend_subdir = any(p.lower().startswith("frontend/") for p in all_blueprint_files)
        fe_cwd = "frontend" if has_frontend_subdir else "."
        has_backend_api = uses_uv or any(
            p.lower().startswith("backend/") or "/api/" in f"/{p.lower()}"
            for p in all_blueprint_files
        )

        extra_rules: list[str] = []
        if uses_uv:
            alembic_part = (
                " and `uv run alembic init alembic` (configure migrations for PostgreSQL/MySQL)"
                if needs_alembic
                else " (do NOT run `alembic init` unless PostgreSQL/MySQL migrations are required)"
            )
            extra_rules.append(
                f"PYTHON PROJECT SETUP: The pipeline setup step has already initialized `{python_manifest_path}` with `uv init`. "
                "Do NOT rerun `uv init`; inspect the generated manifest and use `uv add ...` for any required dependencies."
                + (
                    f"{alembic_part}. Write all backend modules inside `{python_root}/src/backend/`; do not create a parallel app directory."
                    if python_root == "backend"
                    else f"{alembic_part}. Preserve the existing Python project layout under `{python_root}`."
                )
            )
        if has_router_file:
            extra_rules.append(
                "ROUTER MOUNTING & PREFIXES: After writing any FastAPI router, inspect `main.py` / `api/v1/__init__.py` and mount it via `fs__patch` (`include_router(...)`). "
                "Never duplicate `/api/v1` across `main.py`, `__init__.py`, and `APIRouter(prefix=...)`!"
            )
        if has_test_file:
            extra_rules.append(
                f"SLICE VERIFICATION: Before finishing, execute `fs__run_check(command='uv', args=['run', 'pytest', '-q', ...], cwd='{python_root}')` "
                "on your slice's test file(s) and fix any real failures in your repo/service/router!"
            )
        if has_ts_code:
            if has_backend_api and has_frontend_subdir:
                extra_rules.append(
                    "TYPESCRIPT STRICTNESS: Import ONLY symbols actually exported by `frontend/src/types/index.ts` and `frontend/src/api/endpoints.ts`, "
                    "never duplicate `/api/v1` if `client.ts` sets `baseURL: '/api/v1'`, and run `fs__run_check(command='npx', args=['tsc', '--noEmit'], cwd='frontend')` to verify zero TS errors!"
                )
            else:
                extra_rules.append(
                    f"TYPESCRIPT STRICTNESS: Import ONLY symbols actually exported by existing or newly created modules, and run `fs__run_check(command='npx', args=['tsc', '--noEmit'], cwd='{fe_cwd}')` to verify zero TS errors!"
                )

        extra_block = ("\n" + "\n".join(f"- {r}" for r in extra_rules)) if extra_rules else ""

        invariant_2 = (
            "2. Create/overwrite 'contract.json', 'architecture.md', and 'PROJECT_STATUS.md' via `fs__write_file` (keep 'contract.json' concise, under ~2 KB, with exact module/interface/type names)."
            if is_planner
            else "2. Obey 'contract.json' in <evidence> as Single Source of Truth for table/column/route/type names."
        )

        role_instructions = (
            f"You are the Lead Full-Slice Engineer for '{phase_title}' (node: '{nid}').\n\n"
            f"FILE-BY-FILE IMPLEMENTATION SPECIFICATION FOR THIS VERTICAL SLICE:\n"
            f"{per_file_lines}\n\n"
            "STRICT ENGINEERING INVARIANTS:\n"
            f"1. Assigned Deliverables: {files_quoted}.\n"
            f"{invariant_2}\n"
            "3. Implement the assigned behavior end to end, following the repository's established patterns. If a detail is genuinely unspecified, choose a small conventional default and record it; do not invent extra product scope.\n"
            "4. FILE HANDLING: Check assigned paths using the available file tools. Create missing deliverables directly; for existing files, inspect the relevant content and make focused edits. Do not repeat identical reads or directory listings without new evidence."
            f"{extra_block}\n\n"
            f"RELEVANT PROJECT SPECIFICATIONS FROM USER PROMPT:\n{relevant_prompt_part}"
        ).strip()[:9500]

        if is_planner:
            task_instructions = (
                f"STEP 1: Write {files_quoted} using `fs__write_file` (keep 'contract.json' concise and valid JSON, under ~2 KB). "
                f"STEP 2: Once all 3 files are written, immediately return raw valid JSON with status='completed' and created_files={files_list_str}."
            )
        else:
            step2_tools = (
                "using 'uv init --package'/'uv add' via 'fs__run_check' where applicable, 'fs__write_file' for new files, and 'fs__patch' to mount routers in main.py"
                if (uses_uv or has_router_file)
                else "creating each missing deliverable directly with 'fs__write_file' and updating existing files with 'fs__patch'"
            )
            step3_verify = (
                "pytest / tsc --noEmit"
                if uses_uv and has_ts_code
                else ("pytest" if uses_uv else ("npx tsc --noEmit" if has_ts_code else "relevant build/test check"))
            )
            task_instructions = (
            "STEP 1: Use the provided contract and workspace evidence. If evidence is insufficient for a change, inspect the relevant file or symbol once, then proceed. "
            "Create assigned files that are missing; edit existing files using the available targeted tools. Avoid repeating reads that do not change your understanding. "
                f"STEP 2: Implement complete, production-ready {files_quoted} vertically ({step2_tools}). "
                f"STEP 3: Verify this slice with 'fs__run_check' ({step3_verify}), then return JSON with status='completed' and created_files={files_list_str}."
            )[:9500]

        # Filter out noisy cross-project auto_lesson_* skills while keeping explicit user skills
        clean_skills = [s for s in available_skills if not str(s).startswith("auto_lesson_")][:3]

        agents_list.append({
            "id": ag_id,
            "profile": prof_slug,
            "llm_profile": default_prof,
            "fallback_llm_profiles": [k for k in all_prof_keys if k != default_prof][:3],
            "role_instructions": role_instructions,
            "skills": clean_skills,
            "allowed_tools": allowed_tools,
        })

        agent_nodes_map[nid] = {
            "id": nid,
            "type": "agent",
            "agent_id": ag_id,
            "output_schema": {"$ref": "schemas/step_output.json"},
            "config": {
                "max_iterations": 8,
                "max_tool_calls": 12,
                "max_total_tokens": 30_000,
                "timeout_seconds": 120.0,
                "tool_timeout_seconds": 30.0,
                "approval_mode": "destructive_only",
                "allow_ask_human": False,
                "allow_skill_learning": True,
                "allow_spawn_subagents": False,
                "is_planner": is_planner,
                "task_instructions": task_instructions,
            },
        }
        return nid

    nodes: list[dict[str, Any]] = [{"id": "inp", "type": "input"}]
    edges: list[dict[str, Any]] = []

    arch_nid = _create_agent_and_node(
        node_id_hint="principal_architect",
        profile_hint="principal_system_architect",
        file_specs=[
            {
                "path": "contract.json",
                "responsibility": (
                    f"Single Source of Truth JSON contract covering all {len(all_blueprint_files)} project files, "
                    "database schema, API endpoints (request/response fields), and shared identifiers."
                ),
            },
            {
                "path": "architecture.md",
                "responsibility": "Clear architectural specification with directory tree, data flow, and phase/module contracts.",
            },
            {
                "path": "PROJECT_STATUS.md",
                "responsibility": f"Markdown implementation checklist ('- [ ] `path`') covering all {len(all_blueprint_files)} planned files.",
            },
        ],
        phase_title="Phase 0: System Architecture & Shared Contract",
        req_tools=["fs"],
        is_planner=True,
    )
    nodes.append(agent_nodes_map[arch_nid])
    edges.append({"from": "inp", "to": arch_nid})

    prev_node_id = arch_nid
    last_agent_node_id: str = arch_nid
    last_coding_node_id: str | None = None
    all_assigned_paths_low: set[str] = {p.lower() for p in all_blueprint_files}

    if (needs_uv_setup or needs_frontend_setup) and "run_check" not in available_tools.get("fs", ()):
        raise ValueError("Generated project setup requires the fs.run_check operation, but it is unavailable.")

    def _append_run_check(node_id_hint: str, command: str, args: list[str], cwd: str) -> str:
        setup_id = _alloc_id(node_id_hint, "setup")
        nodes.append({
            "id": setup_id,
            "type": "mcp_call",
            "tool": "fs",
            "operation": "run_check",
            "arguments": {
                "command": command,
                "args": args,
                "cwd": cwd,
                "timeout_seconds": 180,
            },
            "timeout_seconds": 185.0,
        })
        edges.append({"from": prev_node_id, "to": setup_id})
        return setup_id

    if needs_uv_setup:
        python_manifest = workspace_dir / python_manifest_path if workspace_dir else None
        if python_manifest is None or not python_manifest.is_file():
            prev_node_id = _append_run_check(
                "setup_uv_project",
                "uv",
                ["init", "--package", "--vcs", "none", "--no-workspace"],
                python_root,
            )

    if needs_frontend_setup:
        package_json = workspace_dir / package_json_path if workspace_dir else None
        if package_json is None or not package_json.is_file():
            package_agent_id = _create_agent_and_node(
                node_id_hint="setup_frontend_manifest",
                profile_hint="frontend_project_setup",
                file_specs=[{
                    "path": package_json_path,
                    "responsibility": (
                        "Frontend package manifest with dependencies required by the planned UI, "
                        "and working dev/build scripts for the selected frontend stack."
                    ),
                }],
                phase_title="Frontend package setup",
                req_tools=["fs"],
                is_planner=False,
            )
            package_node = agent_nodes_map[package_agent_id]
            package_node["config"]["task_instructions"] = (
                f"Create `{package_json_path}` as a complete frontend package manifest. Include the runtime and "
                "development dependencies needed by the planned frontend and scripts for development and production build. "
                "Do not read the missing manifest; create it with fs__write_file. The next pipeline step runs npm install. "
                f"Return JSON with status='completed' and created_files=['{package_json_path}']."
            )
            for agent in agents_list:
                if agent["id"] == f"ag_{package_agent_id}"[:55]:
                    agent["role_instructions"] = (
                        "You are the frontend package setup specialist. Create only the assigned package manifest. "
                        "Use the architecture and user requirements to choose the required packages and scripts. "
                        "Do not implement application source files."
                    )
                    break
            nodes.append(package_node)
            edges.append({"from": prev_node_id, "to": package_agent_id})
            prev_node_id = package_agent_id
        prev_node_id = _append_run_check(
            "setup_npm_frontend",
            "npm",
            ["install"],
            frontend_root,
        )

    phase_groups = _phase_dependency_groups(raw_phases)
    phase_group_by_index = {
        phase_index: group_index
        for group_index, group in enumerate(phase_groups)
        for phase_index in group
    }
    active_phase_group: int | None = None
    active_parallel_node: str | None = None
    active_parallel_tails: list[str] = []

    def _finish_parallel_phase_group() -> None:
        nonlocal prev_node_id, active_phase_group, active_parallel_node, active_parallel_tails
        if active_parallel_node is not None and active_parallel_tails:
            merge_id = _alloc_id(f"phase_merge_{active_phase_group or 1}", "merge")
            nodes.append({"id": merge_id, "type": "merge", "strategy": "all"})
            edges.extend({"from": tail, "to": merge_id} for tail in active_parallel_tails)
            prev_node_id = merge_id
        active_phase_group = None
        active_parallel_node = None
        active_parallel_tails = []

    phase_order = [phase_index for group in phase_groups for phase_index in group]
    for phase_index in phase_order:
        p_idx = phase_index + 1
        ph = raw_phases[phase_index]
        if not isinstance(ph, Mapping):
            continue
        phase_group_index = phase_group_by_index[p_idx - 1]
        if active_phase_group != phase_group_index:
            _finish_parallel_phase_group()
            active_phase_group = phase_group_index
        phase_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(ph.get("phase_id") or f"phase_{p_idx}")).strip("_")[:28] or f"phase_{p_idx}"
        phase_title = str(ph.get("phase_title") or phase_id)
        role_prof = str(ph.get("role_profile") or phase_id)
        raw_tools = [str(t) for t in (ph.get("recommended_tools") or ["fs"])]

        file_specs: list[dict[str, str]] = []
        for f_obj in (ph.get("files") or []):
            if isinstance(f_obj, Mapping) and isinstance(f_obj.get("path"), str):
                clean_p = f_obj["path"].strip().replace("\\", "/").lstrip("./")
                if clean_p and clean_p not in ("contract.json", "architecture.md", "PROJECT_STATUS.md"):
                    if needs_uv_setup and clean_p.lower() == python_manifest_path.lower():
                        continue
                    if needs_frontend_setup and clean_p.lower() == package_json_path.lower():
                        continue
                    file_specs.append({
                        "path": clean_p,
                        "responsibility": str(f_obj.get("responsibility") or f"Implement complete working code for {clean_p}.").strip(),
                    })

        if not file_specs:
            continue

        phase_group = phase_groups[phase_group_index]
        is_parallel_phase = len(phase_group) > 1
        if is_parallel_phase and active_parallel_node is None:
            active_parallel_node = _alloc_id(f"phase_parallel_{phase_group_index + 1}", "parallel")
            nodes.append({"id": active_parallel_node, "type": "parallel"})
            edges.append({"from": prev_node_id, "to": active_parallel_node})
        phase_parent_id = active_parallel_node if is_parallel_phase else prev_node_id

        # Ensure essential runnable bootstrap files are never omitted by the blueprint LLM
        phase_paths_low = {f["path"].lower() for f in file_specs}
        has_be_py = any(p.startswith("backend/") and p.endswith(".py") for p in phase_paths_low)
        if has_be_py:
            has_any_main = any(
                p.endswith(("/main.py", "/app.py")) and p.startswith("backend/")
                for p in (all_assigned_paths_low | phase_paths_low)
            )
            if not has_any_main:
                be_main = (
                    "backend/src/backend/main.py"
                    if any(p.startswith("backend/src/") for p in phase_paths_low)
                    or not any(p.startswith("backend/app/") for p in phase_paths_low)
                    else "backend/app/main.py"
                )
                file_specs.append({
                    "path": be_main,
                    "responsibility": "FastAPI application entrypoint mounting all API routers, CORS middleware, lifespan/DB init, and /health endpoint.",
                })
                all_assigned_paths_low.add(be_main.lower())
            if "backend/requirements.txt" not in all_assigned_paths_low:
                all_assigned_paths_low.add("backend/pyproject.toml")

        frontend_extensions = (".html", ".css", ".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte")
        is_frontend_work = any(f["path"].lower().endswith(frontend_extensions) for f in file_specs)
        if is_frontend_work and "web" in available_tools and "web" not in raw_tools:
            raw_tools.append("web")

        chunks = [
            file_specs[i : i + max_files_per_node]
            for i in range(0, len(file_specs), max_files_per_node)
        ]
        phase_tail_id = phase_parent_id
        is_infra_phase = any(w in f"{phase_id} {role_prof}".lower() for w in ("infra", "devops", "observability", "docker"))
        for c_idx, chunk in enumerate(chunks, start=1):
            node_hint = phase_id if len(chunks) == 1 else f"{phase_id}_{c_idx}"
            nid = _create_agent_and_node(
                node_id_hint=node_hint,
                profile_hint=role_prof,
                file_specs=chunk,
                phase_title=phase_title,
                req_tools=raw_tools,
                is_planner=False,
            )
            nodes.append(agent_nodes_map[nid])
            edges.append({"from": phase_tail_id, "to": nid})
            phase_tail_id = nid
            last_agent_node_id = nid
            if not is_infra_phase:
                last_coding_node_id = nid
        if is_parallel_phase:
            active_parallel_tails.append(phase_tail_id)
        else:
            prev_node_id = phase_tail_id

    _finish_parallel_phase_group()

    # Single lightweight final validator + gate at the end of the pipeline
    # Route validation failures back to the last application coding node (not DevOps/infra)
    fix_target_node_id = last_coding_node_id or last_agent_node_id
    nodes.append({"id": "qa_validator", "type": "validator", "output_schema": {"$ref": "schemas/step_output.json"}})
    nodes.append({"id": "gate_final", "type": "condition"})
    nodes.append({"id": "out", "type": "output"})
    edges.append({"from": prev_node_id, "to": "qa_validator"})
    edges.append({"from": "qa_validator", "to": "gate_final"})
    edges.append({
        "from": "gate_final",
        "to": "out",
        "condition": {"field": "nodes.qa_validator.output.valid", "op": "eq", "value": True},
    })
    edges.append({
        "from": "gate_final",
        "to": fix_target_node_id,
        "is_default": True,
        "back_edge": {"max_traversals": 2, "on_exhausted": "escalate"},
        "input_mapping": [{"to": "feedback", "from": "nodes.qa_validator.output.feedback"}],
    })

    # Wire automatic cross-provider fallback_profiles across all verified Keyring profiles
    wired_profiles: dict[str, dict[str, Any]] = {}
    for pk, pdict in profiles.items():
        p_prov = str(pdict.get("provider", "")).lower()
        others = [k for k in all_prof_keys if k != pk]
        # Prefer different-provider fallbacks first so 429/413/503 on one provider fails over cleanly
        others.sort(key=lambda k: 0 if str(profiles[k].get("provider", "")).lower() != p_prov else 1)
        wired_profiles[pk] = {
            **pdict,
            "fallback_profiles": others[:4],
        }

    compiled_spec = {
        "schema_version": 1,
        "pipeline": {"id": clean_pid, "name": pipe_name, "version": 1},
        "interactive_review": True,
        "default_llm_profile": default_prof,
        "llm_profiles": wired_profiles,
        "agents": agents_list,
        "nodes": nodes,
        "edges": edges,
    }
    typed_spec = PipelineSpec.model_validate(compiled_spec)
    report = validate_pipeline(typed_spec)
    if not report.ok:
        details = "; ".join(issue.message for issue in report.errors[:6])
        raise ValueError(f"Generated graph failed preflight validation: {details}")

    setup_calls = [
        node for node in nodes
        if node.get("type") == "mcp_call"
        and node.get("tool") == "fs"
        and node.get("operation") == "run_check"
    ]
    if needs_uv_setup and workspace_dir is not None and not (workspace_dir / python_manifest_path).is_file():
        if not any(node.get("arguments", {}).get("command") == "uv" for node in setup_calls):
            raise ValueError("Generated graph preflight failed: Python project is missing its uv initialization step.")
    if needs_frontend_setup and not any(
        node.get("arguments", {}).get("command") == "npm"
        and node.get("arguments", {}).get("args") == ["install"]
        for node in setup_calls
    ):
        raise ValueError("Generated graph preflight failed: frontend project is missing its npm install step.")
    return compiled_spec


async def generate_pipeline_from_prompt(
    *,
    prompt: str,
    adapter_factory: AdapterFactory,
    secret_store: SecretStore | None,
    runtime_home: Path | None,
    available_tools: Mapping[str, Sequence[str]] | Sequence[str],
    tool_guides: Mapping[str, Mapping[str, Any]] | None = None,
    model_presets: Sequence[Any] = (),
    default_credentials_ref: str = "live_key",
    selected_provider: str = "",
    selected_model: str = "",
    workspace_dir: Path | None = None,
    available_skills: Sequence[str] = (),
) -> dict[str, Any]:
    if isinstance(available_tools, Mapping):
        tools_map: dict[str, Sequence[str]] = {str(k): list(v) for k, v in available_tools.items()}
    else:
        tools_map = {
            str(t): (
                ["list_dir", "read", "read_outline", "read_range", "grep", "write_file", "patch", "edit_lines", "delete_file", "move_file", "run_check"]
                if str(t) == "fs"
                else ["fetch_page", "search_web", "preview_workspace", "browser_open", "browser_snapshot", "browser_act"]
                if str(t) == "web"
                else ["read"]
            )
            for t in available_tools
        }
    if "fs" not in tools_map:
        tools_map["fs"] = ["list_dir", "read", "read_outline", "read_range", "grep", "write_file", "patch", "edit_lines", "delete_file", "move_file", "run_check"]

    profiles = _discover_verified_profiles(
        runtime_home=runtime_home,
        secret_store=secret_store,
        model_presets=model_presets,
        selected_provider=selected_provider,
        selected_model=selected_model,
    )
    if not profiles:
        raise ValueError("No verified API keys found in Keyring. Add at least one API key in '4. MCP & Secrets'.")

    discovered_skills: list[str] = list(available_skills)
    if workspace_dir is not None and (workspace_dir / ".agent_memory" / "skills").is_dir():
        for sk_f in (workspace_dir / ".agent_memory" / "skills").glob("*.md"):
            if sk_f.stem not in discovered_skills:
                discovered_skills.append(sk_f.stem)
    if runtime_home is not None and (runtime_home / "skills").is_dir():
        for sk_f in (runtime_home / "skills").rglob("*.md"):
            slug_cand = sk_f.parent.name if sk_f.name == "SKILL.md" else sk_f.stem
            if slug_cand not in discovered_skills:
                discovered_skills.append(slug_cand)

    catalog_summary: dict[str, Any] = {}
    for slug, ops in tools_map.items():
        g = (tool_guides or {}).get(slug) or BUILTIN_MCP_DOCS.get(slug, {})
        catalog_summary[slug] = {
            "description": g.get("description", ""),
            "operations": list(ops),
            "usage_guide": g.get("usage_guide", ""),
            "operation_hints": g.get("operation_hints", {}),
        }

    user_message = (
        f"NORMALIZED MCP TOOLS CATALOG (with permissions and usage rules):\n"
        f"{json.dumps(catalog_summary, ensure_ascii=False, indent=2)}\n\n"
        f"USER PROJECT PROMPT:\n{prompt}\n\n"
        "Design a repository blueprint sized to the actual request. Prefer a compact graph without omitting necessary work."
    )

    sel_p = (selected_provider or "").strip().lower()
    sel_m = (selected_model or "").strip().lower()

    def _profile_priority(kv: tuple[str, dict[str, Any]]) -> tuple[int, int]:
        _, p = kv
        prov = str(p.get("provider", "")).lower()
        mod = str(p.get("model", "")).lower()
        if sel_p and sel_m and prov == sel_p and mod == sel_m:
            return (0, 0)
        if sel_p and prov == sel_p:
            return (1, 0)
        if prov == "groq":
            return (2, 0 if "120b" in mod else 1)
        if prov in ("openrouter", "openai", "cerebras"):
            return (3, 0)
        if prov in ("gemini", "google"):
            # Prefer Flash over Pro on Free Tier (Pro often has limit: 0)
            return (4, 0 if "flash" in mod else 1)
        return (5, 0)

    sorted_prof_items = sorted(profiles.items(), key=_profile_priority)

    last_error: Exception | None = None
    generation_loop = asyncio.get_running_loop()
    generation_deadline = generation_loop.time() + 60.0
    for prof_id, prof_dict in sorted_prof_items:
        remaining_budget = generation_deadline - generation_loop.time()
        if remaining_budget <= 0:
            break
        try:
            is_gemini = prof_dict["provider"].lower() in ("gemini", "google")
            eff_max_out = 8192 if is_gemini else 4096
            eff_win = max(int(prof_dict.get("context_window", 32768)), 65536 if is_gemini else 32768)

            llm_prof = LLMProfile(
                provider=SpecId(prof_dict["provider"]),
                model=prof_dict["model"],
                credentials_ref=SpecId(prof_dict["credentials_ref"]),
                base_url=DEFAULT_PROVIDER_BASE_URLS.get(prof_dict["provider"].lower()),
                context_window=eff_win,
                reserved_response_tokens=eff_max_out,
            )
            adapter = adapter_factory(llm_prof)
            req = LLMRequest(
                model=llm_prof.model,
                messages=(
                    ChatMessage(role="system", content=_BLUEPRINT_ARCHITECT_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_message),
                ),
                tools=(),
                max_tokens=eff_max_out,
                temperature=0.0,
            )
            resp = await asyncio.wait_for(
                adapter.generate(req),
                timeout=min(35.0, remaining_budget),
            )
            cleaned = extract_json_payload(resp.content or "")
            parsed, _ = loads_strict(cleaned)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("phases"), list) and parsed["phases"]:
                preflight_blueprint = _preflight_blueprint_stacks(parsed, prompt, workspace_dir)
                return _compile_blueprint_to_pipeline_spec(
                    preflight_blueprint,
                    profiles,
                    tools_map,
                    available_skills=discovered_skills,
                    user_prompt=prompt,
                    workspace_dir=workspace_dir,
                    max_files_per_node=4,
                )
        except Exception as exc:
            logger.warning(
                "Pipeline blueprint compilation attempt with profile '%s' (%s) failed: %s",
                prof_id,
                prof_dict.get("model"),
                exc,
            )
            last_error = exc
            continue

    detail = str(last_error) if last_error is not None else "generation time budget exhausted before a blueprint was produced"
    raise RuntimeError(f"LLM pipeline compiler failed within the 60-second generation budget: {detail}")
