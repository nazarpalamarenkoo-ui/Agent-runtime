import json
from pathlib import Path
import sqlite3
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.states import RunStatus
from agent_runtime.engine.engine import Engine
from agent_runtime.llm.contracts import (
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.migrations import get_migration_sql, migrate, split_sql_statements
from agent_runtime.validation.schema_resolver import SnapshotSchemaResolver

MEM_SCHEMAS = {
    "schemas/out.json": {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
    }
}


def test_migration_v1_to_v2_creates_backup_and_tables(tmp_path: Path):
    db_file = tmp_path / "test_mig.db"
    backup_dir = tmp_path / "backups"

    conn = sqlite3.connect(str(db_file))
    try:
        sql_v1 = get_migration_sql("0001_initial.sql")
        for stmt in split_sql_statements(sql_v1):
            conn.execute(stmt)
        conn.execute("PRAGMA user_version = 1;")
        conn.commit()

        migrate(conn, backup_dir=backup_dir)

        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        assert ver == 7
        assert (backup_dir / "db_backup_v1.sqlite").exists()

        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        assert "project_episodes" in tables
        assert "learned_skills" in tables
    finally:
        conn.close()


class SkillLearningAndRecallLLM:
    def __init__(self) -> None:
        self.call_count = 0
        self.system_prompts: list[str] = []
        self.user_prompts: list[str] = []

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self.call_count += 1
        self.system_prompts.append(req.system_prompt or "")
        self.user_prompts.append(req.prompt or "")

        # In run 1 step 1, agent saves a learned skill via memory__save_skill
        if self.call_count == 1:
            return LLMResponse(
                model=req.model,
                tool_calls=(
                    ToolCallMessage(
                        id="save_sk_1",
                        type="function",
                        function=ToolCallFunction(
                            name="memory__save_skill",
                            arguments={
                                "slug": "strict_dom_ids",
                                "title": "Strict DOM ID Matching",
                                "rule": "Always use #calc-btn and #result-output in both HTML and JS.",
                            },
                        ),
                    ),
                ),
            )
        return LLMResponse(
            model=req.model,
            content=json.dumps({"result": f"done_call_{self.call_count}"}),
        )


@pytest.mark.asyncio
async def test_cached_context_episodes_and_self_learned_skills_across_runs(tmp_path: Path):
    ws = tmp_path / "project_ws"
    ws.mkdir()
    (ws / "existing_app.py").write_text("print('hello')\n", encoding="utf-8")

    rt = tmp_path / "runtime_home"
    resolver = SnapshotSchemaResolver(MEM_SCHEMAS)
    llm = SkillLearningAndRecallLLM()

    spec = PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "mem_pipe", "name": "Memory & Skills Pipeline", "version": 1},
        "default_llm_profile": "def",
        "llm_profiles": {
            "def": {"provider": "mock", "model": "m1", "credentials_ref": "c1"}
        },
        "agents": [
            {
                "id": "dev_ag",
                "profile": "fullstack_dev",
                "skills": [],
            }
        ],
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "work",
                "type": "agent",
                "agent_id": "dev_ag",
                "output_schema": {"$ref": "schemas/out.json"},
                "config": {
                    "max_iterations": 4,
                    "allow_skill_learning": True,
                },
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "work"},
            {"from": "work", "to": "out"},
        ],
    })

    async with open_storage(rt, SystemClock()) as storage:
        engine = Engine(storage, llm_adapter=llm, schema_resolver=resolver, storage_home=rt)

        # RUN 1: agent saves 'strict_dom_ids' skill and completes Run 1
        r1 = await engine.start_run(spec, {"task": "initial setup"}, workspace=ws)
        assert r1.status == RunStatus.succeeded

        # Verify skill file created at workspace/.agent_memory/skills/strict_dom_ids.md
        assert (ws / ".agent_memory" / "skills" / "strict_dom_ids.md").is_file()

        # Verify Run 1 episode saved in project_episodes table
        episodes = await engine.list_episodes(workspace=ws)
        assert len(episodes) == 1
        assert "initial setup" in episodes[0].task_summary

        # RUN 2: run in same workspace — agent should automatically receive:
        # 1) learned skill 'strict_dom_ids' in system prompt <untrusted_skills>
        # 2) Cached Context (Run 1 summary and workspace file map) in user prompt <evidence>
        r2 = await engine.start_run(spec, {"task": "second feature"}, workspace=ws)
        assert r2.status == RunStatus.succeeded

        run2_sys_prompt = llm.system_prompts[-1]
        run2_user_prompt = llm.user_prompts[-1]

        assert "<untrusted_skills>" in run2_sys_prompt
        assert "Always use #calc-btn and #result-output in both HTML and JS." in run2_sys_prompt

        assert 'source="cached_context"' in run2_user_prompt
        assert "initial setup" in run2_user_prompt
        assert "existing_app.py" in run2_user_prompt
