import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.engine.engine import Engine
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import events as event_repo
from agent_runtime.storage.repositories import nodes as node_repo
from agent_runtime.storage.repositories import runs as run_repo
from tests.support.crash_runner import SCHEMAS
from tests.support.fake_llm import DictSchemaResolver, FakeLLMAdapter


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_step7_phase2_crash_and_recovery(tmp_path: Path) -> None:
    db_dir = tmp_path / "runtime_db"
    ready_file = tmp_path / "ready.flag"
    repo_root = _find_repo_root()

    env = dict(os.environ)
    src_dir = repo_root / "src"
    paths_to_add = [str(src_dir), str(repo_root)]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        env["PYTHONPATH"] = os.pathsep.join(paths_to_add + [existing_pp])
    else:
        env["PYTHONPATH"] = os.pathsep.join(paths_to_add)

    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.support.crash_runner", str(db_dir), str(ready_file)],
        cwd=repo_root,
        env=env,
    )

    try:
        # Wait until process writes ready.flag (agent started and logged llm.started)
        deadline = time.time() + 10.0
        while not ready_file.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert ready_file.exists(), "Crashed runner process failed to reach LLM call"

        # Terminate the runner process abruptly
        proc.kill()
        proc.wait()

        # New process recovers the database
        async with open_storage(db_dir, SystemClock()) as storage:
            # 1. Verify state at crash
            running_runs = await storage.read(
                lambda c: run_repo.list_runs_by_status(c, [RunStatus.running])
            )
            assert len(running_runs) == 1
            crashed_run_id = running_runs[0].run_id

            # 2. Reconcile
            engine = Engine(
                storage,
                llm_adapter=FakeLLMAdapter([{"summary": "Recovered result"}]),
                schema_resolver=DictSchemaResolver(SCHEMAS),
            )
            report = await engine.recover_all()

            assert crashed_run_id in report.runs_to_recovering
            assert crashed_run_id in report.runs_resumed_running
            assert NodeKey.of(crashed_run_id, "task", 1) in report.nodes_recovered_to_ready

            # 3. Resume run to completion
            final_run = await engine.resume_run(crashed_run_id, wait=True)
            assert final_run.status == RunStatus.succeeded

            # 4. Verify node execution state and attempt == 2
            task_node = await storage.read(
                lambda c: node_repo.get_node(c, NodeKey.of(crashed_run_id, "task", 1))
            )
            assert task_node is not None
            assert task_node.status == NodeStatus.succeeded
            assert task_node.attempt == 2

            # 5. Verify no duplicate completion events for attempt 1
            all_events = await storage.read(lambda c: event_repo.events_after(c, crashed_run_id, limit=200))
            attempt1_completions = [
                e for e in all_events
                if e.node_id == "task" and e.attempt == 1 and e.type in ("llm.completed", "node.transition")
                and getattr(e.data, "to_status", None) == NodeStatus.succeeded
            ]
            assert len(attempt1_completions) == 0

            attempt2_completions = [
                e for e in all_events
                if e.node_id == "task" and e.attempt == 2 and e.type == "llm.completed"
            ]
            assert len(attempt2_completions) == 1

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()