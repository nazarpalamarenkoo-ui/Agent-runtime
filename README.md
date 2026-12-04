# agent-runtime

Local-first multi-agent workflow engine, ReAct coding harness, and visual workbench. Runs on Windows and Linux with a single Python wheel (bundled Web UI included, no Node.js required at runtime).

## What It Does

- **DAG + Loop Orchestration**: Execute multi-step pipelines with parallel branches, conditional routing, bounded `back_edge` fix loops, merge reducers, and human-in-the-loop (HITL) approval gates.
- **Autonomous Agent Harness**: ReAct tool loop with step-level SQLite checkpoints, read-loop / read-before-write guards, disk-verified outputs, and context compaction.
- **MCP Tool Isolation**: Runs filesystem (`fs`), shell/process (`shell`), web/browser (`web`), HTTP, and Telegram tools as isolated stdio MCP subprocesses with OS process-tree cleanup and TOCTOU-safe workspace path jailing.
- **Provider-Agnostic LLM Routing**: Direct OpenAI-compatible client supporting Groq, Gemini, OpenAI, OpenRouter, and local Ollama (native SSE streaming) with context-aware failover.
- **Workbench UI + CLI**: Manage multiple projects, workflow tabs, live execution streams, HITL approvals, MCP servers, keyring secrets, learned skills, and interactive project chat.

## Requirements

- Python `>=3.11`
- `uv` (recommended for tool installation and builds)
- Node.js `>=20` (only needed when rebuilding the frontend from source)
- Optional: Docker / WSL2 (for containerized shell sandbox), Playwright (`pip install "agent-runtime[web]"`)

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
