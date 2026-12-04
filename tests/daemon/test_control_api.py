import asyncio
from datetime import timedelta
import json
from pathlib import Path
import httpx
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.common.ids import PayloadId, RunId
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.daemon.app import create_control_app
from agent_runtime.daemon.discovery import read_control_file
from agent_runtime.daemon.lifecycle import DaemonServer
from agent_runtime.daemon.paths import control_json_path, tokens_dir_path
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.storage.repositories import payloads as payloads_repo


class FastEchoLLM:
    async def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(model=request.model, content='{"result": "done_via_api"}')


def _sample_spec_dict() -> dict:
    return {
        "schema_version": 1,
        "pipeline": {"id": "api_pipe", "name": "API Pipeline", "version": 1},
        "default_llm_profile": "default",
        "llm_profiles": {
            "default": {
                "provider": "mock",
                "model": "mock-1",
                "credentials_ref": "cred_1",
            }
        },
        "agents": [{"id": "ag1", "profile": "assistant"}],
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "agent_node",
                "type": "agent",
                "agent_id": "ag1",
                "output_schema": {"$ref": "schemas/out.json"},
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "agent_node"},
            {"from": "agent_node", "to": "out"},
        ],
    }


SAMPLE_SCHEMAS = {
    "schemas/out.json": {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
        "additionalProperties": False,
    }
}


@pytest.mark.asyncio
async def test_control_api_security_middleware_and_tokens(tmp_path: Path):
    server = DaemonServer(
        runtime_home=tmp_path,
        is_daemon_process=False,
        llm_adapter=FastEchoLLM(),
        app_factory=lambda s: create_control_app(s, max_body_bytes=1024, sse_heartbeat_seconds=0.5),
    )

    serve_task = asyncio.create_task(server.serve())
    try:
        for _ in range(60):
            if control_json_path(tmp_path).exists():
                break
            await asyncio.sleep(0.05)

        info = read_control_file(tmp_path)
        assert info is not None
        base_url = f"http://127.0.0.1:{info.port}"

        token_file = tokens_dir_path(tmp_path) / "default.token"
        assert token_file.exists()
        default_token = token_file.read_text(encoding="utf-8").strip()
        auth_headers = {"Authorization": f"Bearer {default_token}"}

        async with httpx.AsyncClient(base_url=base_url) as client:
            # 1. Invalid Host -> 403
            r_host = await client.get(
                "/v1/status",
                headers={**auth_headers, "Host": "evil.example.com"},
            )
            assert r_host.status_code == 403
            assert r_host.json()["error"]["code"] == "forbidden_host"

            # 2. Any Origin -> 403
            r_origin = await client.get(
                "/v1/status",
                headers={**auth_headers, "Origin": "http://localhost:3000"},
            )
            assert r_origin.status_code == 403
            assert r_origin.json()["error"]["code"] == "forbidden_origin"

            # 3. Token in URL query -> 403
            r_url_tok = await client.get(
                f"/v1/status?token={default_token}",
                headers=auth_headers,
            )
            assert r_url_tok.status_code == 403
            assert r_url_tok.json()["error"]["code"] == "token_in_url_forbidden"

            # 4. Missing token -> 401
            r_no_auth = await client.get("/v1/status")
            assert r_no_auth.status_code == 401

            # 5. POST without application/json -> 415
            r_bad_ct = await client.post(
                "/v1/runs",
                content=b"plain text",
                headers={**auth_headers, "Content-Type": "text/plain"},
            )
            assert r_bad_ct.status_code == 415

            # 6. POST exceeding body limit (1024 bytes) -> 413
            r_large = await client.post(
                "/v1/runs",
                content=json.dumps({"padding": "X" * 2048}).encode("utf-8"),
                headers={**auth_headers, "Content-Type": "application/json"},
            )
            assert r_large.status_code == 413

            # 7. Create new client and immediately revoke token
            r_add = await client.post(
                "/v1/clients",
                json={"client_name": "temp_cli"},
                headers=auth_headers,
            )
            assert r_add.status_code == 201
            temp_token_path = Path(r_add.json()["token_file"])
            temp_token = temp_token_path.read_text(encoding="utf-8").strip()

            # Verify DB stores only SHA-256 hash, not plaintext token
            assert server.storage is not None
            db_rows = await server.storage.read(
                lambda conn: conn.execute("SELECT token_sha256 FROM api_clients WHERE client_name = 'temp_cli';").fetchall()
            )
            assert len(db_rows) == 1
            assert db_rows[0][0] != temp_token
            assert len(db_rows[0][0]) == 64

            # Client works before revocation
            r_ok = await client.get("/v1/handshake", headers={"Authorization": f"Bearer {temp_token}"})
            assert r_ok.status_code == 200
            assert r_ok.json()["client"] == "temp_cli"

            # Revoke token — takes effect immediately
            r_rev = await client.post("/v1/clients/temp_cli/revoke", json={}, headers=auth_headers)
            assert r_rev.status_code == 200
            assert not temp_token_path.exists()

            r_denied = await client.get("/v1/handshake", headers={"Authorization": f"Bearer {temp_token}"})
            assert r_denied.status_code == 401

            # 8. Verify no token leaked into daemon log file
            assert server.log_path is not None
            log_text = server.log_path.read_text(encoding="utf-8")
            assert default_token not in log_text
            assert temp_token not in log_text

            # Stop daemon via POST /v1/shutdown
            r_shut = await client.post("/v1/shutdown", json={"drain_timeout": 0.5}, headers=auth_headers)
            assert r_shut.status_code == 200

        await asyncio.wait_for(serve_task, timeout=5.0)
    finally:
        if not serve_task.done():
            server.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_control_api_runs_sse_last_event_id_and_expired_payload(tmp_path: Path):
    ws_dir = tmp_path / "project_ws"
    ws_dir.mkdir()
    daemon_home = tmp_path / "daemon_home"

    server = DaemonServer(
        runtime_home=daemon_home,
        is_daemon_process=False,
        llm_adapter=FastEchoLLM(),
        app_factory=lambda s: create_control_app(s, sse_heartbeat_seconds=0.3),
    )

    serve_task = asyncio.create_task(server.serve())
    try:
        for _ in range(60):
            if control_json_path(daemon_home).exists():
                break
            await asyncio.sleep(0.05)

        info = read_control_file(daemon_home)
        assert info is not None
        base_url = f"http://127.0.0.1:{info.port}"
        default_token = (tokens_dir_path(daemon_home) / "default.token").read_text(encoding="utf-8").strip()
        headers = {"Authorization": f"Bearer {default_token}"}

        async with httpx.AsyncClient(base_url=base_url) as client:
            # 1. Start Run via POST /v1/runs (202 Accepted)
            r_start = await client.post(
                "/v1/runs",
                json={
                    "spec": _sample_spec_dict(),
                    "input": {"q": "hello"},
                    "workspace": str(ws_dir),
                    "schemas": SAMPLE_SCHEMAS,
                },
                headers=headers,
            )
            assert r_start.status_code == 202
            run_id = r_start.json()["run_id"]

            # Wait for Run completion
            for _ in range(40):
                r_det = await client.get(f"/v1/runs/{run_id}", headers=headers)
                assert r_det.status_code == 200
                if r_det.json()["run"]["status"] == "succeeded":
                    assert r_det.json()["output"] == {"result": "done_via_api"}
                    break
                await asyncio.sleep(0.05)

            # 2. Verify events and SSE resume via Last-Event-ID
            r_evs = await client.get(f"/v1/runs/{run_id}/events?after=0", headers=headers)
            assert r_evs.status_code == 200
            all_evs = r_evs.json()["events"]
            assert len(all_evs) >= 4
            mid_seq = all_evs[1]["seq"]

            # Connect to SSE with Last-Event-ID = mid_seq
            received_seqs: list[int] = []
            async with client.stream(
                "GET",
                f"/v1/runs/{run_id}/stream",
                headers={**headers, "Last-Event-ID": str(mid_seq)},
            ) as sse_resp:
                assert sse_resp.status_code == 200
                async for line in sse_resp.aiter_lines():
                    if line.startswith("id: "):
                        seq_num = int(line[4:].strip())
                        received_seqs.append(seq_num)
                        if seq_num == all_evs[-1]["seq"]:
                            break

            assert all(s > mid_seq for s in received_seqs)
            assert received_seqs[-1] == all_evs[-1]["seq"]

            # 3. Verify expired payload returns 410 Gone
            assert server.storage is not None
            now = SystemClock().now()
            exp_id = PayloadId("payload_expired_test")
            await server.storage.write(
                lambda tx: payloads_repo.insert_payload(
                    tx.conn,
                    PayloadRecord(
                        payload_id=exp_id,
                        run_id=RunId(run_id),
                        kind=PayloadKind.llm_prompt,
                        content={"msg": "old"},
                        created_at=now - timedelta(days=40),
                        expires_at=now - timedelta(days=10),
                    ),
                )
            )
            r_exp = await client.get(f"/v1/payloads/{exp_id}", headers=headers)
            assert r_exp.status_code == 410
            assert r_exp.json()["error"]["code"] == "payload_expired"

            await client.post("/v1/shutdown", json={"drain_timeout": 0.1}, headers=headers)

        await asyncio.wait_for(serve_task, timeout=5.0)
    finally:
        if not serve_task.done():
            server.request_shutdown(drain_timeout=0.0)
            await asyncio.gather(serve_task, return_exceptions=True)