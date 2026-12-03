from __future__ import annotations

from pathlib import Path
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.engine.chat_runner import run_chat_turn
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import projects as proj_repo


class _EchoChatAdapter:
    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        last_user = request.prompt
        return LLMResponse(
            content=f"Echo reply to: {last_user}",
            model=request.model,
        )


@pytest.mark.asyncio
async def test_projects_workflows_and_chat_crud_and_turn(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    ws1 = tmp_path / "ws_os"
    ws2 = tmp_path / "ws_web"
    ws1.mkdir()
    ws2.mkdir()

    async with open_storage(db_dir, SystemClock()) as storage:
        now = storage.clock.now().isoformat()

        # 1. Create two isolated projects
        p1 = await storage.write(
            lambda tx: proj_repo.create_project(tx.conn, name="OS Kernel", workspace_path=str(ws1), now_iso=now)
        )
        p2 = await storage.write(
            lambda tx: proj_repo.create_project(tx.conn, name="Web App", workspace_path=str(ws2), now_iso=now)
        )
        all_projs = await storage.read(proj_repo.list_projects)
        assert len(all_projs) == 2

        # 2. Multiple workflows inside project 1
        wf1 = await storage.write(
            lambda tx: proj_repo.create_workflow(
                tx.conn,
                project_id=p1["project_id"],
                name="Build Kernel",
                nodes=[{"id": "inp"}],
                edges=[],
                now_iso=now,
            )
        )
        wf2 = await storage.write(
            lambda tx: proj_repo.create_workflow(
                tx.conn,
                project_id=p1["project_id"],
                name="QEMU Smoke",
                nodes=[{"id": "inp"}, {"id": "out"}],
                edges=[{"id": "e1", "source": "inp", "target": "out"}],
                now_iso=now,
            )
        )
        wfs_p1 = await storage.read(lambda c: proj_repo.list_workflows(c, p1["project_id"]))
        wfs_p2 = await storage.read(lambda c: proj_repo.list_workflows(c, p2["project_id"]))
        assert len(wfs_p1) == 2
        assert len(wfs_p2) == 0

        # Update workflow 1
        upd = await storage.write(
            lambda tx: proj_repo.update_workflow(
                tx.conn, wf1["workflow_id"], task_prompt="Build x86_64 kernel", now_iso=now
            )
        )
        assert upd is not None and upd["task_prompt"] == "Build x86_64 kernel"

        # 3. Interactive chat thread + multi-turn memory + auto-title
        th = await storage.write(
            lambda tx: proj_repo.create_chat_thread(
                tx.conn,
                project_id=p1["project_id"],
                title="New Chat",
                provider="groq",
                model="qwen/qwen3.8-27b",
                tools=[],
                now_iso=now,
            )
        )
        fake_adapter = _EchoChatAdapter()

        res1 = await run_chat_turn(
            storage=storage,
            thread_id=th["thread_id"],
            user_content="Explain how GDT works in x86_64",
            adapter_factory=lambda _prof: fake_adapter,
        )
        assert res1["ok"] is True
        assert "GDT" in res1["assistant_message"]["content"]

        # Thread auto-titled from first message
        th_after = await storage.read(lambda c: proj_repo.get_chat_thread(c, th["thread_id"]))
        assert th_after is not None
        assert th_after["title"].startswith("Explain how GDT")

        # Second turn includes prior conversation history
        res2 = await run_chat_turn(
            storage=storage,
            thread_id=th["thread_id"],
            user_content="Now show TSS descriptor",
            adapter_factory=lambda _prof: fake_adapter,
        )
        assert res2["ok"] is True
        assert len(fake_adapter.requests) == 2
        # Turn 2 messages: system + prior user + prior assistant + new user = 4
        assert len(fake_adapter.requests[1].messages) == 4

        # Deleting project cascades workflows and chats
        assert await storage.write(lambda tx: proj_repo.delete_project(tx.conn, p1["project_id"])) is True
        assert await storage.read(lambda c: proj_repo.list_workflows(c, p1["project_id"])) == []
        assert await storage.read(lambda c: proj_repo.list_chat_threads(c, p1["project_id"])) == []
