# Architecture Decision Records

This document explains why `agent-runtime` is built the way it is and why specific off-the-shelf frameworks and libraries were deliberately not used.

## Core Principle: Minimal Dependencies

Every architectural choice in this repository is governed by a strict **minimal-dependencies** rule:

- Prefer Python's standard library (`sqlite3`, `asyncio`, `ast`, `ctypes`, `fcntl`/`msvcrt`, `socket`) and small, stable primitives (`httpx`, `pydantic`, `starlette`, `uvicorn`) over heavy meta-frameworks.
- Keep the base wheel under ~1 MB and installable in seconds via `uv tool install` without requiring external services (Postgres, Redis, Docker) or native toolchains (Rust, C++ compilers, Node.js at runtime).
- Gate heavy capabilities (Playwright, Docker, WSL2) behind explicit opt-in extras or runtime configuration so users never pay for dependencies they do not use.
- Only add a third-party dependency when it solves a genuinely non-trivial problem (e.g., ASGI serving, strict schema validation, MCP protocol framing, OS keyring integration) and has a small, predictable surface area.

---

## ADR-01: Custom DAG Engine & ReAct Harness Instead of LangGraph / CrewAI / AutoGen

**Decision**: Build a deterministic state-machine DAG runner (`engine/runner.py`, `state_machine/`) and a dedicated ReAct loop (`harness/loop.py`) directly on top of SQLite and Pydantic v2.

**Why not LangGraph / CrewAI / AutoGen**:
- **Crash recovery with real side effects**: Framework checkpointing typically snapshots in-memory graph state, not *intent-before-mutation*. When a coding agent runs a write tool and the process is killed (`SIGKILL` / `taskkill /F`), we must record `tool.intent` before executing and mark the node `indeterminate` on restart rather than blindly replaying the mutation.
- **Strict context control**: Off-the-shelf agent frameworks hide prompt assembly behind opaque message chains. Under tight provider limits (e.g., Groq 7K–8K TPM or local Ollama 8K context), we need deterministic byte budgeting, atomic `(assistant, tool)` pair eviction, `<compacted_history>` generation, and emergency cascading compaction (`context/manager.py`).
- **Debuggability & dependency footprint**: Every state transition, tool call, and guard rejection (`HarnessGuards`) is plain Python backed by SQLite rows. There is no third-party orchestration runtime to monkey-patch when a model loops on `fs__read` or hallucinates `created_files`.

**Trade-off**: More code to own and maintain internally (currently mitigated by splitting guards, checkpoints, and route modules with targeted unit tests).

---

## ADR-02: Custom `httpx` OpenAI-Compatible Client Instead of `openai` / `litellm` SDKs

**Decision**: Implement `OpenAICompatAdapter` (`llm/openai_compat.py`), `ModelCapabilities` (`llm/capabilities.py`), and `FallbackLLMAdapter` (`llm/router.py`) directly on `httpx.AsyncClient`.

**Why not `litellm` or official provider SDKs**:
- **Dependency bloat and churn**: `litellm` pulls dozens of transitive dependencies and frequently breaks on minor updates. Almost every target provider (Groq, Gemini OpenAI-compat, OpenAI, OpenRouter, Ollama) speaks the same `/v1/chat/completions` wire format.
- **Security guarantees**: Our client explicitly rejects HTTP 3xx redirects (SSRF protection), enforces per-secret `allowed_hosts`, strips secrets from all error messages and logs, and enforces hard response-size limits while streaming.
- **Provider-specific realities**: Handling Groq's `on_demand` TPM/OTPM limits (dynamic `max_tokens`, fast-fail on daily TPD 429, auto-shrink on OTPM errors), Ollama's native SSE streaming, small-model text-embedded JSON tool-call fallback, and context trimming during failover (`128K -> 8K`) is cleaner and more predictable in ~100 lines of `capabilities.py` + `router.py` than fighting SDK middleware.

**Trade-off**: Non-OpenAI-compatible APIs (e.g., native Anthropic Messages API) require a small dedicated adapter if added later.

---

## ADR-03: SQLite WAL Single-Writer Actor Instead of PostgreSQL + Redis + Celery

**Decision**: Use embedded SQLite in WAL mode with a single-writer thread actor (`storage/writer.py`), concurrent read connections, and numbered SQL migrations (`storage/sql/0001`–`0007`). This is the runtime's current local persistence implementation, not a user-selectable backend abstraction.

**Why not Postgres / Redis / Celery**:
- **Zero-ops local install**: A developer should be able to run `uv tool install` and `agentctl ui` without spinning up database containers or message brokers.
- **Atomic multi-table invariants**: Updating `runs`, `node_executions`, `events`, `tool_calls`, and `harness_checkpoints` in one SQLite transaction eliminates distributed consistency bugs between a queue and a database.
- **Sufficient throughput**: A local daemon executes 1–5 concurrent runs. SQLite WAL handles thousands of writes/sec with sub-millisecond reads and trivial single-file backups.

**Trade-off**: Single-machine only. Horizontal multi-node scaling is an explicit non-goal for the local runtime. Users can choose PostgreSQL, Redis, or another stack for applications generated by workflows; replacing the runtime's own SQLite storage requires implementing and wiring an adapter and is not currently a configuration toggle.

---

## ADR-04: Local Loopback Daemon + Bundled Web UI Instead of Electron / Tauri or Pure CLI

**Decision**: Run a headless background daemon on an ephemeral loopback port (`127.0.0.1:0`) guarded by `DaemonLock`, paired with a React SPA bundled inside the Python wheel (`src/agent_runtime/ui_dist/`) and served by `daemon/ui_server.py`.

**Why not Electron / Tauri**:
- **Build & binary overhead**: Electron ships a ~150MB Chromium runtime; Tauri requires a Rust toolchain and native OS packaging (`.msi`, `.deb`, `.AppImage`) for every target.
- **Decoupled lifecycle**: Keeping the execution engine in a background daemon means closing the browser tab does not kill running pipelines, and both `agentctl` CLI and the Web UI share the exact same live state and SSE event stream.
- **Browser security**: `ControlSecurityMiddleware` rejects non-loopback `Host` headers (DNS rebinding), rejects any `Origin` header (CSRF/SSRF), and requires SHA-256-hashed Bearer tokens. The local UI server injects the Bearer token server-side when proxying `/v1/*`, so credentials are never exposed to browser JS.

**Trade-off**: Opening the UI uses the user's existing browser (or Edge `--app` mode on Windows) rather than a custom native window frame.

---

## ADR-05: Isolated MCP Subprocesses & Kernel-Verified Path Jail Instead of In-Process Tools

**Decision**: Run tools (`fs`, `shell`, `web`) as isolated stdio MCP subprocesses attached to OS process-tree guards (`WindowsJobObject` on Windows, `prctl(PR_SET_PDEATHSIG)` + `os.killpg` on Linux), and verify every file handle via `path_jail.py`.

**Why not plain Python tool functions**:
- **Process isolation & cleanup**: A runaway subprocess or hung tool call can be hard-killed at the OS level without destabilizing the daemon event loop. On hard daemon crash, the OS kernel automatically kills child MCP trees.
- **TOCTOU safety**: Checking `Path.resolve()` before `open()` is vulnerable to symlink/junction swap races. `path_jail.py` opens files without `O_TRUNC` (with `O_NOFOLLOW` on Linux) and verifies the kernel-resolved path of the open handle (`GetFinalPathNameByHandleW` on Windows, `/proc/self/fd/<fd>` on Linux) before reading or truncating.
- **Extensibility**: Standard MCP stdio means users can plug in any third-party MCP server via `agentctl mcp add` with SHA-256 binary pinning.

**Trade-off**: Small startup latency (~100–300ms) when spawning a new MCP session for a run.

---

## ADR-06: Byte-Based Heuristic Token Estimator Instead of `tiktoken`

**Decision**: Estimate context budgets conservatively using UTF-8 byte length (`context/estimator.py`) rather than loading model-specific BPE tokenizers.

**Why not `tiktoken` / `transformers` tokenizers**:
- **Multi-model mismatch**: Runs mix Groq (`gpt-oss`, `qwen`, `llama`), Gemini, and local Ollama models, each with a different tokenizer. `tiktoken` is only exact for OpenAI models and still drifts on Qwen/Llama/Gemini.
- **Offline & lightweight**: Zero vocabulary file downloads, zero Rust/C++ tokenizer build issues, and deterministic behavior on Cyrillic/multibyte UTF-8 where naive character counts severely underestimate token usage.

**Trade-off**: Estimates are intentionally conservative (~1.3–1.6x on English/code), which slightly under-utilizes raw context windows in exchange for avoiding unexpected provider overflow errors.

---

## ADR-07: Opt-In Heavy Sandboxes & Minimal Core Dependencies

**Decision**: Default `shell_mcp_server` to `host_restricted` (workspace-scoped subprocesses) and keep Docker, WSL2, and Playwright strictly opt-in (`[project.optional-dependencies] web`).

**Why**:
- Requiring Docker Desktop or a ~300MB Playwright browser binary just to install a local coding agent kills adoption on laptops with limited RAM/VRAM (e.g., 4GB VRAM / 16GB RAM).
- Users who need container isolation or headless browser screenshots can opt in without bloating the base 750KB wheel.

**Trade-off**: In `host_restricted` mode, shell isolation relies on command/path guards rather than kernel namespaces; untrusted code should be run with the `docker` sandbox mode enabled.

---

## ADR-08: Page-Aware PDF Extraction Instead of a Hand-Rolled Fallback

**Decision**: Use `pypdf` for bounded PDF text extraction and page-aware search in the built-in filesystem MCP tool. Cache a small number of extracted documents for the lifetime of a tool session. Keep Poppler's `pdftotext` as a time- and output-bounded fallback, and report parser errors to agents explicitly.

**Why**:
- A regex-based parser over raw compressed PDF streams is slow, loses page provenance, and can leave an agent stuck while processing a large file.
- Page numbers let source-grounded workflows cite and revisit the relevant section without dumping the full book into every prompt.
- Explicit extraction limits and errors distinguish “no matching evidence” from “the document could not be searched.”

**Trade-off**: PDF extraction adds a focused pure-Python dependency and has bounded coverage for large documents; scanned/image-only PDFs still need OCR support, which is not included in the core runtime.
