# System Architecture

## 1. Overview

`agent-runtime` is a local-first, cross-platform (Windows and Linux/POSIX) **extensible agent-workflow sandbox** and visual workbench. Users can compose graphs, customize agent prompts and tool access, register MCP integrations, and extend the runtime for their own use cases. It combines a deterministic DAG workflow runner (branching, parallel execution, bounded fix loops, HITL gates) with a ReAct coding agent harness, isolated MCP tool subprocesses, and a bundled React Web UI shipped inside a single Python wheel.

The current runtime uses SQLite WAL for local persistence. Workflow authors can generate applications with a user-selected stack, but runtime persistence is not yet a drop-in configurable SQLite/PostgreSQL/Redis backend; adding another runtime backend requires implementing and wiring its adapter.

```mermaid
flowchart TB
    subgraph Clients["Clients"]
        UI["Web Workbench UI<br/>(Bundled ui_dist/ via ui_server.py)"]
        CLI["agentctl CLI<br/>(src/agent_runtime/cli/)"]
    end

    subgraph Daemon["Local Control Daemon (127.0.0.1:<ephemeral>)"]
        SEC["ControlSecurityMiddleware<br/>(Host, Origin, Bearer SHA-256, Body Limit)"]
        API["Control API + SSE Stream<br/>(daemon/app.py + daemon/routes/*)"]
        LOCK["DaemonLock + Exclusive Socket<br/>(msvcrt / fcntl.flock)"]
    end

    subgraph Core["Orchestration & Execution Core"]
        ENG["Engine & PipelineRunner<br/>(DAG Scheduler, Retries, Step-Back)"]
        CHAT["Interactive Chat Runner<br/>(engine/chat_runner.py)"]
        EXEC["Node Executors<br/>(Agent, Validator, Merge, Condition, Knowledge, n8n)"]
        HARN["AgentHarness ReAct Loop<br/>(HarnessGuards, Policy, Checkpoints, Subagents)"]
        CTX["Context Compiler<br/>(Budgeting, Compaction Ladder, Repo Map)"]
    end

    subgraph LLM["LLM Layer"]
        CAPS["ModelCapabilities<br/>(Groq TPM/OTPM, Ollama 8K, Gemini, OpenAI)"]
        ROUTER["FallbackLLMAdapter<br/>(Context-Aware Failover)"]
        OAI["OpenAICompatAdapter<br/>(HTTP + Ollama SSE + Tool Fallback Parser)"]
    end

    subgraph Tools["MCP Tool Mesh (Isolated Subprocesses)"]
        MGR["McpSessionManager<br/>(JobObject / PR_SET_PDEATHSIG)"]
        FS["fs (file_mcp_server)"]
        SH["shell (shell_mcp_server)"]
        WEB["web (web_mcp_server)"]
        EXT["http / telegram / custom MCP"]
    end

    subgraph Data["Persistence & Workspace"]
        DB["SQLite WAL Single-Writer<br/>(Schema v7: runs, nodes, events, checkpoints, projects, chats, memory)"]
        WS["Workspace Path Jail<br/>(GetFinalPathNameByHandleW / O_NOFOLLOW + /proc/self/fd)"]
        KEY["KeyringSecretStore<br/>(OS Keyring + Headless Env Fallback)"]
    end

    UI --> SEC
    CLI --> SEC
    SEC --> API
    API --> ENG
    API --> CHAT
    ENG --> EXEC
    EXEC --> HARN
    HARN --> CTX
    HARN --> ROUTER
    CHAT --> ROUTER
    ROUTER --> CAPS
    ROUTER --> OAI
    HARN --> MGR
    CHAT --> MGR
    MGR --> FS
    MGR --> SH
    MGR --> WEB
    MGR --> EXT
    FS --> WS
    SH --> WS
    ENG --> DB
    HARN --> DB
    API --> DB
    OAI --> KEY
```

---

## 2. Backend Subsystems (`src/agent_runtime/`)

### 2.1 Contracts & Static Validation
- **`contracts/`**: Strict Pydantic v2 models (`extra="forbid"`, `StrictInt`, `StrictFiniteFloat`, `SpecId`, `UtcDatetime`) defining pipelines, 14+ node types, edges (`back_edge` bounds), `LLMProfile` (with `fallback_profiles`), `AgentNodeConfig` (`approval_mode`: `strict` / `destructive_only` / `autonomous`), `ToolEffect`, events, payloads, artifacts, and error codes.
- **`validation/`**: Offline pipeline validator checking DAG topology, bounded cycles, references, condition routing, and JSON Schema `$ref` resolution (`SnapshotSchemaResolver` freezes schemas into `spec_snapshots` at run start).

### 2.2 Control Daemon, UI Server & CLI
- **`daemon/app.py` & `daemon/routes/`**: Starlette ASGI Control API split into modular route groups (`routes/projects_chats.py`, `routes/memory_skills.py`) with `ControlSecurityMiddleware`, SSE event streams (`/v1/events/stream`, `/v1/runs/{run_id}/stream`), HITL approve/reject/resolve, MCP/secret hot-reload, pipeline generation, and git-checkpointed self-upgrade.
- **`daemon/ui_server.py`**: Standalone Starlette server launched by `agentctl ui`. Serves the bundled `src/agent_runtime/ui_dist/` SPA, proxies `/v1/*` (including SSE) to the daemon with server-side Bearer authentication, and implements `/__ui/*` local bridge routes without Node.js.
- **`daemon/lock.py`, `socket_bind.py`, `lifecycle.py`, `auth.py`, `discovery.py`**: Single-instance OS file locking (`msvcrt` / `fcntl.flock`), exclusive loopback binding (`SO_EXCLUSIVEADDRUSE` / `SO_REUSEADDR`), SHA-256-hashed client Bearer tokens, atomic `control.json` discovery, and process-tree termination on `daemon stop`.
- **`cli/main.py` & `cli/client.py`**: `agentctl` CLI and synchronous loopback `ControlClient` (`trust_env=False`, SSE `Last-Event-ID` resume).

### 2.3 Orchestration Engine & Node Executors (`engine/`)
- **`engine.py` & `runner.py`**: Concurrency-bounded run manager (`max_active_runs`) and DAG `PipelineRunner` driving parallel branches, `ConditionNode` skipping, `back_edge` fix iterations, upstream symbol step-back, retries, and crash-recovery startup.
- **`scheduler.py`, `predicates.py`, `reducers.py`, `resolver.py`, `preflight.py`**: Pure scheduling triggers, dot-path predicates, built-in merge reducers (`merge_dicts`, `concat_lists`, `keyed_by_node`), input resolution, and preflight checks.
- **`pipeline_generator.py`**: Generates vertical-slice `PipelineSpec` graphs (`principal_architect` -> `implementation_*` capped at 4 files/node -> `qa_validator` -> `gate_final`).
- **`chat_runner.py`**: Multi-turn interactive project chat sharing `AdapterFactory`, `McpSessionManager`, `_compact_json_schema`, and `HarnessGuards`.
- **`executors/`**: `AgentExecutor`, `ValidatorNode` + `verify_registry.py` (`.agent-runtime.yml` + auto-detected verifiers for `pytest`, `tsc`, `vitest`, `cargo`, `go`, `cmake`, `make`), `ParallelNodeExecutor` / `MergeNodeExecutor`, `KnowledgeSearchExecutor` (BM25), `ModelInferExecutor`, and deterministic `n8n_nodes`.

### 2.4 Agent Harness (`harness/`)
- **`loop.py` (`AgentHarness`)**: Multi-step ReAct loop with parallel read-only tool batches, sequential write execution, step-level SQLite checkpoints (`checkpoints.py`), HITL approval pauses (`modified_args` + steering feedback), and disk-verified `created_files` checks (`output_guard.py`).
- **`guards.py` (`HarnessGuards`)**: Shared loop protection for both pipelines and chat — blocks re-reading unmodified files after 2 reads, blocks all read variants on `FILE_NOT_FOUND` paths until written, enforces `ReadBeforeWriteGuard` on >2KB files (exempting planner docs), and injects an action nudge after 4+ consecutive read-only steps.
- **`builtins.py`**: Built-in virtual tools (`runtime__ask_human`, `memory__save_skill`, `runtime__spawn_subagents`) and `_compact_json_schema()` stripping Pydantic/FastMCP boilerplate to reduce prompt overhead.

### 2.5 Context Management (`context/`)
- **`manager.py` (`compile_context`)**: Enforces the 1/3 tool-schema ceiling, reserves response tokens and safety margin, and applies a multi-stage compaction ladder: byte-truncation -> stubbing old turns -> proactive `<compacted_history>` compaction above 70% history budget -> atomic FIFO turn eviction -> emergency cascading compaction for real windows (`>= 2000` tokens).
- **`estimator.py` & `repo_map.py`**: Conservative UTF-8 byte-based `HeuristicTokenEstimator` and multi-language symbol map generator (Python AST + TS/JS/Rust/C/C++/Go/Asm regex).

### 2.6 LLM Layer (`llm/`)
- **`capabilities.py`**: Central `ModelCapabilities` registry (`resolve_model_capabilities`, `compute_effective_max_tokens`) handling Groq `on_demand` TPM/OTPM ceilings, Ollama 8K SSE streaming, reasoning models, and loopback proxies.
- **`router.py` (`FallbackLLMAdapter`)**: Context-aware failover across backup profiles, automatically trimming middle turns and clamping `max_tokens` when switching to smaller context windows.
- **`openai_compat.py`, `live_stream.py`, `cassette.py`, `recording.py`**: Direct `httpx` client with fast-fail on daily TPD/RPD/413 quotas, OTPM auto-shrink, Ollama SSE streaming, small-model text JSON tool-call parsing, and SHA-256 golden cassette record/replay.

### 2.7 MCP Tool Mesh & Built-in Servers (`mcp/`, `tools/`)
- **`mcp/`**: Isolated per-run stdio MCP subprocess sessions (`manager.py`, `session.py`), SHA-256 executable pinning (`recipes.py`), and OS process-tree cleanup (`job_object.py`).
- **`tools/`**: Built-in MCP servers — `file_mcp_server.py` (`fs`, including bounded structured document extraction through `read_document` and page-aware PDF search), `shell_mcp_server.py` (`shell`: `host_restricted` default + opt-in `docker`/`wsl`), `web_mcp_server.py` (`web`: SSRF-protected fetch/search + opt-in Playwright), `http_mcp_server.py`, and `telegram_mcp_server.py`.

### 2.8 Storage, State Machine & Crash Recovery (`storage/`, `state_machine/`, `recovery/`)
- **SQLite WAL single-writer actor** (`storage/writer.py`, `connection.py`, `migrations.py`) with 7 schema migrations:
  - `0001_initial.sql`: `spec_snapshots`, `runs`, `node_executions`, `edge_traversals`, `events`, `payloads`, `tool_calls`, `artifacts`, `clients`
  - `0002_memory_and_skills.sql`: `project_episodes`, `learned_skills`
  - `0003_media_artifacts.sql`: media artifact columns
  - `0004_harness_checkpoints.sql`: `harness_checkpoints`
  - `0005_projects_and_chats.sql`: `projects`, `workflows`, `chat_threads`, `chat_messages`
  - `0006_profile_scoped_skills.sql`: profile-aware skill identity
  - `0007_episode_outcomes.sql`: succeeded/failed episode outcomes
- **`state_machine/` & `recovery/`**: Explicit transition tables (`tables.py`) and startup reconciliation (`scan.py`, `reconcile.py`, `reevaluate.py`) that marks interrupted mutations `indeterminate` / `waiting_for_approval`.

### 2.9 Security, Packaging & Utilities (`security/`, `common/`, `packaging/`, `platform/`)
- **`security/`**: TOCTOU-safe `path_jail.py`, `denylist.py` (blocks `runtime_home`, `.git/`, `.env`, `~/.ssh`, `~/.aws`), and `guarded_command.py`.
- **`common/`**: `KeyringSecretStore` (OS keyring + headless env fallback), `redaction.py`, `worktree.py`.
- **`packaging/bundle.py` & `platform/auth.py`**: SHA-256 verified ZIP pipeline bundles and device JWT auth.

---

## 3. Frontend Workbench (`ui/src/`)

Built with React 18, TypeScript, Tailwind CSS v3, Vite 6, `@xyflow/react` v13, `@dagrejs/dagre`, `react-resizable-panels` v4, Zustand, and CodeMirror 6. Compiles into `src/agent_runtime/ui_dist/` for wheel distribution.

- **State & Compiler**: `store/useWorkbenchStore.ts` (projects, workflow tabs with auto-save, canvas nodes/edges, theme), `lib/specCompiler.ts` (visual graph -> `PipelineSpec` v1 JSON), `lib/liveActivity.ts` (SSE events -> structured thought/tool cards).
- **Views**: `canvas/` (`WorkflowCanvas`, `WorkflowNode`, `NodePickerModal`), `inspector/` (`NodeInspector`, `CodeEditorField`), `execution/ExecutionDrawer.tsx` (live activity + quick HITL), `chat/ChatView.tsx` (kept mounted via CSS `hidden` + 2s poll fallback), `runs/RunsView.tsx`, `hitl/HitlView.tsx`, `mcp/McpSecretsView.tsx`, `memory/MemorySkillsView.tsx`, `upgrade/SelfUpgradeView.tsx`.

---

## 4. Cross-Platform OS Abstraction

| Capability | Windows (`win32`) | Linux / POSIX | Module |
|---|---|---|---|
| Daemon lock | `msvcrt.locking(LK_NBLCK)` | `fcntl.flock(LOCK_EX \| LOCK_NB)` + `0o700` | `daemon/lock.py` |
| Loopback socket | `SO_EXCLUSIVEADDRUSE` | `SO_REUSEADDR` (no `SO_REUSEPORT`) | `daemon/socket_bind.py` |
| Daemon spawn | `CREATE_NO_WINDOW \| CREATE_NEW_PROCESS_GROUP` | `start_new_session=True` | `daemon/lifecycle.py` |
| Child cleanup | `WindowsJobObject` (`KILL_ON_JOB_CLOSE`) | `prctl(PR_SET_PDEATHSIG, SIGKILL)` + `os.killpg` | `mcp/job_object.py` |
| Path jail TOCTOU | `GetFinalPathNameByHandleW` + `st_reparse_tag` | `os.O_NOFOLLOW` + `/proc/self/fd/<fd>` | `security/path_jail.py` |
| Secret storage | Windows Credential Manager (`keyring`) | SecretService (`keyring`) + env fallback | `common/secrets.py` |
| Shell sandbox | `create_subprocess_shell` / Docker / WSL2 | `bash`/`sh` / Docker | `tools/shell_mcp_server.py` |

---

## 5. Packaging & Distribution

`uv build --wheel` packages only `src/agent_runtime/` (Python code, SQL migrations, and `ui_dist/`). Entry points `agentctl` and `agent-runtime` resolve to `agent_runtime.cli.main:main`, allowing single-command installation (`uv tool install <wheel>`) without Node.js or repository files.
