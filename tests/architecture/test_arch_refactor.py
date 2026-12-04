from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.testclient import TestClient

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import RunId
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.daemon.routes import (
    build_memory_skills_routes,
    build_projects_and_chats_routes,
)
from agent_runtime.harness.guards import HarnessGuards
from agent_runtime.llm.capabilities import (
    compute_effective_max_tokens,
    resolve_model_capabilities,
)
from agent_runtime.llm.contracts import (
    ChatMessage,
    LLMError,
    LLMRequest,
    LLMResponse,
)
from agent_runtime.llm.router import FallbackCandidate, FallbackLLMAdapter
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import runs as runs_repo


def test_model_capabilities_resolution_and_max_tokens() -> None:
    groq_oss = resolve_model_capabilities(
        provider="groq",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        context_window=131_072,
        reserved_response_tokens=4096,
    )
    assert groq_oss.effective_context_window == 11_000
    assert groq_oss.effective_reserved_tokens == 1500
    assert groq_oss.is_reasoning_model is True
    assert groq_oss.supports_json_object_mode is False
    assert groq_oss.use_sse_streaming is False
    dyn_max = compute_effective_max_tokens(
        groq_oss,
        1500,
        api_messages=[{"role": "user", "content": "hi"}],
        tools_payload=[],
    )
    assert dyn_max == 4096

    groq_qwen = resolve_model_capabilities(
        provider="groq",
        model="qwen/qwen3.8-27b",
        base_url="https://api.groq.com/openai/v1",
        context_window=32_768,
        reserved_response_tokens=2048,
    )
    assert groq_qwen.groq_otpm_cap == 950
    assert compute_effective_max_tokens(groq_qwen, 2048, api_messages=[], tools_payload=[]) == 950

    ollama = resolve_model_capabilities(
        provider="ollama",
        model="qwen2.5-coder:7b-instruct-q4_K_M",
        base_url="http://127.0.0.1:11434/v1",
        context_window=32_768,
        reserved_response_tokens=2048,
    )
    assert ollama.use_sse_streaming is True
    assert ollama.effective_context_window == 8192

    loopback_proxy = resolve_model_capabilities(
        provider="openai",
        model="fake-gpt",
        base_url="http://127.0.0.1:58239/v1",
        context_window=32_768,
        reserved_response_tokens=1024,
    )
    assert loopback_proxy.use_sse_streaming is False


@pytest.mark.asyncio
async def test_fallback_adapter_trims_context_for_smaller_window() -> None:
    captured: list[LLMRequest] = []

    class FailingPrimary:
        async def generate(self, request: LLMRequest) -> LLMResponse:
            raise LLMError(code=ErrorCode.llm_rate_limit, message="429 quota exceeded")

    class RecordingBackup:
        async def generate(self, request: LLMRequest) -> LLMResponse:
            captured.append(request)
            return LLMResponse(model=request.model, content='{"status":"ok"}', finish_reason="stop")

    router = FallbackLLMAdapter(
        [
            FallbackCandidate(
                profile_id="primary",
                model="gemini-3.8-flash",
                adapter=FailingPrimary(),
                context_window=128_000,
                reserved_response_tokens=8192,
            ),
            FallbackCandidate(
                profile_id="backup",
                model="qwen2.5-coder:7b",
                adapter=RecordingBackup(),
                context_window=1500,
                reserved_response_tokens=1024,
            ),
        ]
    )

    big_msgs = [
        ChatMessage(role="system", content="SYS"),
        ChatMessage(role="user", content="TASK"),
        ChatMessage(role="assistant", content="A" * 3000),
        ChatMessage(role="tool", tool_call_id="c1", content="T" * 3000),
        ChatMessage(role="assistant", content="RECENT"),
    ]
    req = LLMRequest(model="gemini-3.8-flash", messages=tuple(big_msgs), max_tokens=4096)
    resp = await router.generate(req)
    assert resp.model == "qwen2.5-coder:7b"
    assert len(captured) == 1
    sent = captured[0]
    assert sent.max_tokens == 1024
    assert sent.messages[0].content == "SYS"
    assert sent.messages[1].content == "TASK"
    assert sent.messages[-1].content == "RECENT"
    assert len(sent.messages) < len(big_msgs)
    assert sent.messages[2].role != "tool"


def test_harness_guards_read_loop_missing_rbw_and_nudge(tmp_path: Path) -> None:
    guards = HarnessGuards(max_reads_per_path=2, read_only_nudge_threshold=4)

    # Read loop guard triggers on 3rd read of unmodified path
    assert guards.check_read_guard("fs", "read", {"path": "src/App.tsx"}) is None
    guards.record_success("fs", "read", {"path": "src/App.tsx"})
    guards.record_success("fs", "read_range", {"path": "src/App.tsx"})
    blocked = guards.check_read_guard("fs", "read_range", {"path": "src/App.tsx"})
    assert blocked is not None and "Read Loop Guard" in blocked

    # Write resets read count for that path
    guards.record_success("fs", "patch", {"path": "src/App.tsx"}, is_mutation=True)
    assert guards.check_read_guard("fs", "read", {"path": "src/App.tsx"}) is None

    # FILE_NOT_FOUND blocks all read variants until file is written
    hinted, cache_sig = guards.record_error("fs", "read", {"path": "src/New.ts"}, "FILE_NOT_FOUND: missing")
    assert cache_sig is True and "fs__write_file" in hinted
    assert guards.is_blocked_read("fs", "read_range", {"path": "src/New.ts"}) is True
    guards.record_success("fs", "write_file", {"path": "src/New.ts"}, is_mutation=True)
    assert guards.is_blocked_read("fs", "read", {"path": "src/New.ts"}) is False

    # ReadBeforeWrite guard blocks blind overwrite of large existing file, exempts contract.json
    (tmp_path / "big.ts").write_text("x" * 3000, encoding="utf-8")
    (tmp_path / "contract.json").write_text("x" * 3000, encoding="utf-8")
    rbw_big = guards.check_read_before_write_guard("fs", "write_file", {"path": "big.ts"}, tmp_path)
    assert rbw_big is not None and "ReadBeforeWrite Guard" in rbw_big
    assert guards.check_read_before_write_guard("fs", "write_file", {"path": "contract.json"}, tmp_path) is None

    # Consecutive read-only steps nudge
    for _ in range(3):
        guards.end_step(step_had_progress=False)
        assert guards.build_read_only_nudge() is None
    guards.end_step(step_had_progress=False)
    assert guards.build_read_only_nudge() is not None
    guards.end_step(step_had_progress=True)
    assert guards.build_read_only_nudge() is None


@pytest.mark.asyncio
async def test_reset_run_for_retry_clears_checkpoints_and_resets_nodes(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        run_id = RunId("run_retry_repo_test")
        now_iso = datetime.now(timezone.utc).isoformat()

        def _seed(tx) -> None:
            h64 = "a" * 64
            tx.conn.execute(
                "INSERT INTO spec_snapshots (spec_hash, spec_json, created_at) VALUES (?, ?, ?);",
                (h64, "{}", now_iso),
            )
            tx.conn.execute(
                "INSERT INTO runs (run_id, pipeline_id, spec_hash, status, input, created_at) VALUES (?, ?, ?, ?, ?, ?);",
                (str(run_id), "p1", h64, "failed", "{}", now_iso),
            )
            tx.conn.execute(
                "INSERT INTO node_executions (run_id, node_id, iteration, status, attempt) VALUES (?, ?, ?, ?, ?);",
                (str(run_id), "n_ok", 1, "succeeded", 1),
            )
            tx.conn.execute(
                "INSERT INTO node_executions (run_id, node_id, iteration, status, attempt) VALUES (?, ?, ?, ?, ?);",
                (str(run_id), "n_fail", 1, "failed", 1),
            )
            tx.conn.execute(
                "INSERT INTO harness_checkpoints (run_id, node_id, iteration, step_index, turns_json, action_ledger_json, seen_signatures_json, counters_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (str(run_id), "n_fail", 1, 29, "[]", "[]", "{}", "{}", now_iso),
            )

        await storage.write(_seed)
        reset_cnt = await storage.write(lambda tx: runs_repo.reset_run_for_retry(tx.conn, run_id))
        assert reset_cnt == 1

        def _verify(conn) -> tuple[str, dict[str, str], int]:
            run_st = conn.execute("SELECT status FROM runs WHERE run_id = ?;", (str(run_id),)).fetchone()[0]
            node_rows = dict(
                conn.execute("SELECT node_id, status FROM node_executions WHERE run_id = ?;", (str(run_id),)).fetchall()
            )
            cp_cnt = conn.execute(
                "SELECT COUNT(*) FROM harness_checkpoints WHERE run_id = ?;",
                (str(run_id),),
            ).fetchone()[0]
            return run_st, node_rows, cp_cnt

        run_st, node_rows, cp_cnt = await storage.read(_verify)
        assert run_st == "running"
        assert node_rows["n_ok"] == "succeeded"
        assert node_rows["n_fail"] == "pending"
        assert cp_cnt == 0


@pytest.mark.asyncio
async def test_split_daemon_routes_projects_and_memory(tmp_path: Path) -> None:
    async with open_storage(tmp_path, SystemClock()) as storage:
        class _FakeSkill:
            def __init__(self, slug: str, title: str, content: str) -> None:
                self.slug = slug
                self.title = title
                self.content = content

            def model_dump(self, mode: str = "json") -> dict[str, Any]:
                return {"slug": self.slug, "title": self.title, "content": self.content}

        class _FakeEngine:
            def __init__(self) -> None:
                self._skills: dict[str, _FakeSkill] = {}

            async def list_episodes(self, workspace=None, limit=20):
                return []

            async def list_skills(self, workspace=None, profile=None, limit=50):
                return list(self._skills.values())

            async def add_skill(self, slug, title, content, workspace=None, profile=""):
                sk = _FakeSkill(slug, title, content)
                self._skills[slug] = sk
                return sk

            async def remove_skill(self, slug, workspace=None):
                return self._skills.pop(slug, None) is not None

        server = SimpleNamespace(storage=storage, engine=_FakeEngine())

        async def _parse_json(request):
            return await request.json()

        def _err(code: str, msg: str, status: int, **extra):
            return JSONResponse({"error": {"code": code, "message": msg, **extra}}, status_code=status)

        app = Starlette(
            routes=[
                *build_memory_skills_routes(server, parse_json_body=_parse_json, error_response=_err),
                *build_projects_and_chats_routes(server, parse_json_body=_parse_json, error_response=_err),
            ]
        )

        with TestClient(app) as client:
            r_add = client.post("/v1/memory/skills", json={"slug": "ts_rules", "content": "Always run tsc"})
            assert r_add.status_code == 201
            r_list = client.get("/v1/memory/skills")
            assert r_list.status_code == 200
            assert r_list.json()["skills"][0]["slug"] == "ts_rules"
            r_del = client.delete("/v1/memory/skills/ts_rules")
            assert r_del.status_code == 200

            r_proj = client.post("/v1/projects", json={"name": "Demo", "workspace_path": str(tmp_path)})
            assert r_proj.status_code == 201
            pid = r_proj.json()["project"]["project_id"]
            r_wf = client.post(f"/v1/projects/{pid}/workflows", json={"name": "Flow 1", "nodes": [], "edges": []})
            assert r_wf.status_code == 201
            assert len(client.get(f"/v1/projects/{pid}/workflows").json()["workflows"]) == 1


def test_bundled_ui_server_serves_spa_and_settings(tmp_path: Path) -> None:
    from agent_runtime.daemon.ui_server import create_ui_app

    dist_dir = tmp_path / "ui_dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Agent Runtime UI</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    home = tmp_path / "runtime_home"
    home.mkdir(exist_ok=True)
    app = create_ui_app(home, ui_dist_dir=dist_dir)

    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Agent Runtime UI" in r_idx.text

        r_js = client.get("/assets/app.js")
        assert r_js.status_code == 200
        assert "console.log" in r_js.text

        r_set = client.post("/__ui/user-settings", json={"theme": "dark"})
        assert r_set.status_code == 200
        r_get = client.get("/__ui/user-settings")
        assert r_get.status_code == 200
        assert r_get.json()["theme"] == "dark"

        r_v1 = client.get("/v1/status")
        assert r_v1.status_code == 503
        assert r_v1.json()["error"]["code"] == "daemon_unavailable"
