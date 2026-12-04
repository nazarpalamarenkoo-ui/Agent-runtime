import asyncio
import json
from pathlib import Path
import pytest

from agent_runtime.cli.main import main as cli_main
from agent_runtime.daemon.lifecycle import DaemonServer


@pytest.mark.asyncio
async def test_agentctl_memory_skills_and_episodes_cli(tmp_path: Path, capsys):
    rt_home = tmp_path / "rt_home"
    ws_dir = tmp_path / "project_ws"
    ws_dir.mkdir()

    server = DaemonServer(runtime_home=rt_home, is_daemon_process=False)
    server_task = asyncio.create_task(server.serve())

    try:
        for _ in range(100):
            if server.control_info is not None:
                break
            await asyncio.sleep(0.05)
        assert server.control_info is not None

        rc_add = await asyncio.to_thread(
            cli_main,
            [
                "--runtime-home", str(rt_home),
                "memory", "add-skill", "clean_dom_ids",
                "--title", "Clean DOM IDs",
                "--rule", "Always match IDs between index.html and app.js",
                "--profile", "frontend_dev",
                "--workspace", str(ws_dir),
            ],
        )
        assert rc_add == 0
        out_add = json.loads(capsys.readouterr().out)
        assert out_add["skill"]["slug"] == "clean_dom_ids"
        assert out_add["skill"]["profile"] == "frontend_dev"

        rc_list = await asyncio.to_thread(
            cli_main,
            [
                "--runtime-home", str(rt_home),
                "memory", "skills",
                "--workspace", str(ws_dir),
            ],
        )
        assert rc_list == 0
        out_list = json.loads(capsys.readouterr().out)
        assert len(out_list["skills"]) == 1
        assert out_list["skills"][0]["slug"] == "clean_dom_ids"

        rc_eps = await asyncio.to_thread(
            cli_main,
            [
                "--runtime-home", str(rt_home),
                "memory", "episodes",
                "--workspace", str(ws_dir),
            ],
        )
        assert rc_eps == 0
        out_eps = json.loads(capsys.readouterr().out)
        assert out_eps["episodes"] == []

        rc_rem = await asyncio.to_thread(
            cli_main,
            [
                "--runtime-home", str(rt_home),
                "memory", "remove-skill", "clean_dom_ids",
                "--workspace", str(ws_dir),
            ],
        )
        assert rc_rem == 0
        out_rem = json.loads(capsys.readouterr().out)
        assert out_rem["deleted"] is True

    finally:
        server.request_shutdown(drain_timeout=0.1, force_timeout=1.0)
        await asyncio.wait_for(server_task, timeout=5.0)