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
from agent_runtime.engine.executors.factory import AdapterFactory, DEFAULT_PROVIDER_BASE_URLS
from agent_runtime.harness.react import extract_json_payload
from agent_runtime.llm.contracts import ChatMessage, LLMRequest
from agent_runtime.mcp.contracts import BUILTIN_MCP_DOCS
from agent_runtime.validation.json_io import loads_strict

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
Analyze the user's prompt and available MCP tools, and design a COMPACT, FAST execution plan (1 to 3 cohesive phases maximum!).

CRITICAL SIMPLICITY & SPEED RULES:
- Prefer FEWER, stronger nodes over many tiny nodes! Each node has a warm context and can write and test multiple related files in one session.
- For simple scripts, CLIs, single-service APIs, or small tools: use **1 phase** (`implementation`).
- For full-stack web apps (Backend + Frontend): use **2 phases** (`backend` with API + models + tests, then `frontend` with UI + build check), or **3 phases** only if complex infra/workers are explicitly requested.
- PYTHON BACKEND LAYOUT (`uv init`): Whenever a Python backend uses `uv init`, place ALL backend source files inside `backend/src/backend/` (e.g., `backend/src/backend/main.py`, `backend/src/backend/database.py`, `backend/src/backend/models.py`, `backend/src/backend/routers/...`) and tests in `backend/tests/`. NEVER create a separate `backend/app/` alongside `backend/src/backend/`!
- ALEMBIC: Include `alembic` ONLY if the user explicitly asks for PostgreSQL, MySQL, or Alembic migrations (do NOT add Alembic for simple SQLite apps).
- Start with a clean, working, modular implementation (clean separation of concerns so the user can iteratively upgrade/extend it later — e.g. swap SQLite to Postgres or add Redis).
- Every coding phase MUST include running real verification (`pytest`, `python`, `tsc --noEmit`, `npm run build`) inside the same phase before finishing!

Assign `recommended_tools` per phase from the MCP Tools Catalog (`["fs"]` for backend/infra, `["fs", "web"]` for frontend UI phases).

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
      "files": [
        {
          "path": "<relative/file/path.ext>",
          "responsibility": "<Concise 20-40 word specification of what to implement in this file>"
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


def _compile_blueprint_to_pipeline_spec(
    blueprint: Mapping[str, Any],
    profiles: dict[str, dict[str, Any]],
    available_tools: Mapping[str, Sequence[str]],
    available_skills: Sequence[str],
    user_prompt: str,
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

        uses_uv = any(
            p.lower().endswith("pyproject.toml") or p.lower().startswith("backend/")
            for p in file_paths
        )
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
        has_fe_package = any(p.lower().endswith("package.json") for p in file_paths)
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
                "SCAFFOLDING (`uv init`): Always initialize the Python backend via `fs__run_check` with `command='uv'` "
                "(`args=['init', '--package', '--vcs', 'none', '--no-workspace']`, `cwd='backend'`), install deps via `uv add ...`"
                f"{alembic_part}. Write ALL backend Python modules inside `backend/src/backend/` — NEVER create a parallel `backend/app/` directory!"
            )
        if has_router_file:
            extra_rules.append(
                "ROUTER MOUNTING & PREFIXES: After writing any FastAPI router, inspect `main.py` / `api/v1/__init__.py` and mount it via `fs__patch` (`include_router(...)`). "
                "Never duplicate `/api/v1` across `main.py`, `__init__.py`, and `APIRouter(prefix=...)`!"
            )
        if has_test_file:
            extra_rules.append(
                "SLICE VERIFICATION: Before finishing, execute `fs__run_check(command='uv', args=['run', 'pytest', '-q', ...], cwd='backend')` "
                "on your slice's test file(s) and fix any real failures in your repo/service/router!"
            )
        if has_fe_package:
            extra_rules.append(
                f"FRONTEND INSTALL: Run `fs__run_check(command='npm', args=['install'], cwd='{fe_cwd}')` after creating `package.json`."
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
            "3. Write 100% complete, real business logic. NEVER write empty 'pass', 'NotImplementedError', or dummy 'return {}' / 'return []' stubs!\n"
            "4. NEW FILES: If an assigned deliverable does not exist yet on disk, create it directly with `fs__write_file` — NEVER waste steps calling `fs__read` on files that have not been created yet!"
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
                f"STEP 1: Check 'contract.json' and <evidence id=\"workspace_symbol_map\"> (do NOT re-read preloaded files or call 'fs__read' on files you haven't created yet). "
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
                "max_iterations": 35,
                "max_tool_calls": 80,
                "timeout_seconds": 600.0,
                "tool_timeout_seconds": 120.0,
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

    for p_idx, ph in enumerate(raw_phases, start=1):
        if not isinstance(ph, Mapping):
            continue
        phase_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(ph.get("phase_id") or f"phase_{p_idx}")).strip("_")[:28] or f"phase_{p_idx}"
        phase_title = str(ph.get("phase_title") or phase_id)
        role_prof = str(ph.get("role_profile") or phase_id)
        raw_tools = [str(t) for t in (ph.get("recommended_tools") or ["fs"])]

        file_specs: list[dict[str, str]] = []
        for f_obj in (ph.get("files") or []):
            if isinstance(f_obj, Mapping) and isinstance(f_obj.get("path"), str):
                clean_p = f_obj["path"].strip().replace("\\", "/").lstrip("./")
                if clean_p and clean_p not in ("contract.json", "architecture.md", "PROJECT_STATUS.md"):
                    file_specs.append({
                        "path": clean_p,
                        "responsibility": str(f_obj.get("responsibility") or f"Implement complete working code for {clean_p}.").strip(),
                    })

        if not file_specs:
            continue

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
            if "backend/pyproject.toml" not in all_assigned_paths_low and "backend/requirements.txt" not in all_assigned_paths_low:
                file_specs.insert(0, {
                    "path": "backend/pyproject.toml",
                    "responsibility": "Python project dependencies and pytest configuration for the backend service.",
                })
                all_assigned_paths_low.add("backend/pyproject.toml")

        has_fe_ts = any(p.startswith("frontend/") and p.endswith((".ts", ".tsx")) for p in phase_paths_low)
        if has_fe_ts:
            fe_bootstrap = [
                ("frontend/package.json", "Frontend dependencies (React, Vite, TypeScript, router/client libs) and dev/build scripts."),
                ("frontend/tsconfig.json", "TypeScript compiler configuration matching Vite + React JSX."),
                ("frontend/vite.config.ts", "Vite build & dev server configuration with API proxy to backend."),
                ("frontend/index.html", "HTML shell mounting #root and loading /src/main.tsx."),
                ("frontend/src/main.tsx", "React 18 root entrypoint rendering App inside providers."),
                ("frontend/src/App.tsx", "Root React component with navigation/routing wiring all feature pages together."),
            ]
            for boot_path, boot_resp in fe_bootstrap:
                if boot_path.lower() not in all_assigned_paths_low and boot_path.lower() not in phase_paths_low:
                    file_specs.append({"path": boot_path, "responsibility": boot_resp})
                    all_assigned_paths_low.add(boot_path.lower())

        if any(f["path"].endswith((".html", ".tsx", ".jsx")) for f in file_specs) and "web" in available_tools and "web" not in raw_tools:
            raw_tools.append("web")

        chunks = [
            file_specs[i : i + max_files_per_node]
            for i in range(0, len(file_specs), max_files_per_node)
        ]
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
            edges.append({"from": prev_node_id, "to": nid})
            prev_node_id = nid
            last_agent_node_id = nid
            if not is_infra_phase:
                last_coding_node_id = nid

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

    return {
        "schema_version": 1,
        "pipeline": {"id": clean_pid, "name": pipe_name, "version": 1},
        "interactive_review": True,
        "default_llm_profile": default_prof,
        "llm_profiles": wired_profiles,
        "agents": agents_list,
        "nodes": nodes,
        "edges": edges,
    }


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
        "Design a COMPACT repository blueprint (1 to 3 cohesive phases maximum) now."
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
    for prof_id, prof_dict in sorted_prof_items:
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
            resp = await asyncio.wait_for(adapter.generate(req), timeout=35.0)
            cleaned = extract_json_payload(resp.content or "")
            parsed, _ = loads_strict(cleaned)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("phases"), list) and parsed["phases"]:
                return _compile_blueprint_to_pipeline_spec(
                    parsed,
                    profiles,
                    tools_map,
                    available_skills=discovered_skills,
                    user_prompt=prompt,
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

    raise RuntimeError(f"LLM pipeline compiler failed across available profiles: {last_error}")