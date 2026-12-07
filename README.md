# agent-runtime

`agent-runtime` is an extensible, local-first sandbox for building and running multi-agent workflows. It combines a visual workbench, a ReAct coding harness, and a deterministic graph engine. It runs on Windows and Linux, and the Python wheel bundles the Web UI so Node.js is not needed at runtime.

## What This Project Is

This project is a **sandbox users can shape around their own work**. Users can add or remove agents and graph nodes, change prompts and routing, connect MCP servers, and extend the code with the integrations and tools they need. Workflows and generated projects should follow the user's task and chosen technology stack; the sandbox does not require every project to use one fixed application stack.

There is an important boundary: the **runtime itself currently uses SQLite WAL for local persistence**. Generated applications can use a different stack when the task asks for it, but changing the runtime's own persistence to PostgreSQL, Redis, or another service currently requires implementing and wiring the corresponding storage or queue adapters. A runtime stack selector is not implemented yet.

## What It Does

- **DAG + Loop Orchestration**: Execute multi-step pipelines with parallel branches, conditional routing, bounded `back_edge` fix loops, merge reducers, and human-in-the-loop (HITL) approval gates.
- **Autonomous Agent Harness**: ReAct tool loop with step-level SQLite checkpoints, read-loop / read-before-write guards, disk-verified outputs, and context compaction.
- **MCP Tool Isolation**: Runs filesystem (`fs`), shell/process (`shell`), web/browser (`web`), HTTP, and Telegram tools as isolated stdio MCP subprocesses with OS process-tree cleanup and TOCTOU-safe workspace path jailing.
- **Provider-Agnostic LLM Routing**: Direct OpenAI-compatible client supporting Groq, Gemini, OpenAI, OpenRouter, and local Ollama (native SSE streaming) with context-aware failover.
- **Workbench UI + CLI**: Manage multiple projects, workflow tabs, live execution streams, HITL approvals, MCP servers, keyring secrets, learned skills, and interactive project chat.

See [Workflow Authoring](docs/WORKFLOW_AUTHORING.md) for guidance on reusable prompts, workspace sources, bounded rereads, and artifact generation.

## Requirements

- Python `>=3.11`
- `uv` (recommended for tool installation and builds)
- Node.js `>=20` (only needed when rebuilding the frontend from source)
- Optional: Docker / WSL2 (for containerized shell sandbox), Playwright (`pip install "agent-runtime[web]"`)
- `fs.read_document` extracts bounded, model-readable content from PDF, DOCX, PPTX, XLSX, CSV/TSV, Markdown, SQL, LaTeX, and common text formats. PDF page and slide markers are retained where available; binary document bytes are not passed through as text. PDF text extraction uses bundled `pypdf`, with Poppler's `pdftotext` as a time-bounded fallback. Scanned PDFs still need OCR.

## Install

### From built wheel (recommended)

```bash
uv tool install ./dist/agent_runtime-0.1.0-py3-none-any.whl --force
```

### From source (development)

```bash
uv sync --dev
cd ui && npm ci && npm run build && cd ..
```

## Quickstart

```bash
# 1. Authenticate device token (optional, for platform sync)
agentctl auth login

# 2. Store an LLM provider key in the OS keyring
agentctl secrets set groq_key --hosts api.groq.com
# Headless Linux without D-Bus keyring also supports env vars:
# export GROQ_KEY="gsk_..."

# 3. Register built-in MCP servers (fs, shell, web)
agentctl mcp sync

# 4. Start background daemon and open the bundled Web UI
agentctl ui
```

### Headless CLI Usage

```bash
agentctl daemon start
agentctl pipeline validate ./pipeline.json
agentctl run ./pipeline.json --workspace ./my-project --follow
agentctl runs list
agentctl runs approve <run_id> --wait
agentctl daemon stop
```

`agentctl daemon start` also restarts an already-running daemon, so code changes can be loaded without a separate stop command. The existing daemon is asked to drain for 2 seconds by default; increase this with `--drain-timeout` if a run needs more time to finish.

## Building a Release Wheel

The wheel bundles only `src/agent_runtime/` (Python backend, SQL migrations, and compiled `ui_dist/`). Tests, docs, scripts, and `node_modules` are excluded.

```bash
cd ui
npm ci
npm run build
cd ..
uv build --wheel
# Output: dist/agent_runtime-0.1.0-py3-none-any.whl
```

## Running Tests

```bash
# Full Python test suite
uv run pytest -q

# Frontend typecheck and production build
cd ui && npm run build
```

## Documentation

- [System Architecture](docs/ARCHITECTURE.md) — Complete backend, frontend, storage, API, and cross-platform layout.
- [Architecture Decisions](docs/DECISIONS.md) — Engineering trade-offs and why custom components were chosen over off-the-shelf frameworks.
- [Task Hooks](docs/TASK_HOOKS.md) — Project prompt hooks, repeated-task proposals, and phase dependency rules.
