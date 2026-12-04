from collections.abc import Iterator
from enum import IntEnum
import json
from pathlib import Path
from typing import Any

import httpx

from agent_runtime.daemon.discovery import (
    ControlInfo,
    is_daemon_process_alive,
    read_control_file,
)
from agent_runtime.daemon.paths import resolve_runtime_home, tokens_dir_path

SUPPORTED_PROTOCOL_VERSION: int = 1


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    DAEMON_UNAVAILABLE = 2
    RUN_FAILED = 3
    HUMAN_ATTENTION_REQUIRED = 4


class DaemonUnavailableError(Exception):
    """Raised when the daemon is not running or unreachable (exit code 2)."""


class ControlApiError(Exception):
    """Error returned by the Control API server."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        current_status: str | None = None,
    ) -> None:
        super().__init__(f"[{code}] {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.current_status = current_status


def map_run_status_to_exit_code(status: str, has_indeterminate: bool = False) -> int:
    if has_indeterminate or status in ("waiting_for_approval", "paused_auth", "indeterminate"):
        return int(ExitCode.HUMAN_ATTENTION_REQUIRED)
    if status in ("failed", "cancelled"):
        return int(ExitCode.RUN_FAILED)
    if status == "succeeded":
        return int(ExitCode.OK)
    return int(ExitCode.OK)


class ControlClient:
    """Synchronous Control API client for agentctl using trust_env=False for loopback."""

    def __init__(
        self,
        runtime_home: Path | str | None = None,
        *,
        client_name: str = "default",
        token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.runtime_home = resolve_runtime_home(runtime_home)
        self.client_name = client_name
        self._explicit_token = token
        self.timeout = timeout
        self._handshake_verified = False

    def _resolve_connection(self) -> tuple[ControlInfo, str]:
        info = read_control_file(self.runtime_home)
        if info is None or not is_daemon_process_alive(info):
            raise DaemonUnavailableError(
                f"Daemon is not running in '{self.runtime_home}'. Start it with 'agentctl daemon start'."
            )

        if self._explicit_token:
            raw_token = self._explicit_token
        else:
            token_path = tokens_dir_path(self.runtime_home) / f"{self.client_name}.token"
            if not token_path.exists():
                raise ControlApiError(
                    401,
                    "missing_token",
                    f"Client token file not found at '{token_path}'.",
                )
            raw_token = token_path.read_text(encoding="utf-8").strip()

        return info, raw_token

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        _skip_handshake: bool = False,
    ) -> dict[str, Any]:
        if not self._handshake_verified and not _skip_handshake and path != "/v1/handshake":
            hs = self.handshake()
            proto = hs.get("protocol_version")
            if proto != SUPPORTED_PROTOCOL_VERSION:
                raise ControlApiError(
                    400,
                    "protocol_mismatch",
                    f"Unsupported daemon protocol_version={proto} (expected {SUPPORTED_PROTOCOL_VERSION})",
                )
            self._handshake_verified = True

        info, raw_token = self._resolve_connection()
        base_url = f"http://{info.host}:{info.port}"
        headers: dict[str, str] = {
            "Authorization": f"Bearer {raw_token}",
            "Accept": "application/json",
        }
        content: bytes | None = None
        if method in ("POST", "PUT", "PATCH"):
            headers["Content-Type"] = "application/json"
            payload = json_body if json_body is not None else {}
            content = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        try:
            with httpx.Client(base_url=base_url, timeout=self.timeout, trust_env=False) as client:
                resp = client.request(
                    method,
                    path,
                    content=content,
                    params=params,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise DaemonUnavailableError(f"Failed connecting to daemon at {base_url}: {exc}") from exc

        if resp.status_code >= 400:
            try:
                err_data = resp.json().get("error", {})
                code = err_data.get("code", f"http_{resp.status_code}")
                msg = err_data.get("message", resp.text)
                cur_st = err_data.get("current_status")
            except Exception:
                code = f"http_{resp.status_code}"
                msg = resp.text
                cur_st = None
            raise ControlApiError(resp.status_code, code, msg, current_status=cur_st)

        return resp.json()

    def handshake(self) -> dict[str, Any]:
        res = self._request("GET", "/v1/handshake", _skip_handshake=True)
        self._handshake_verified = True
        return res

    def status(self) -> dict[str, Any]:
        return self._request("GET", "/v1/status")

    def shutdown(self, drain_timeout: float = 2.0, force_timeout: float = 5.0) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/shutdown",
            json_body={"drain_timeout": drain_timeout, "force_timeout": force_timeout},
        )

    def start_run(
        self,
        spec: dict[str, Any],
        run_input: Any = None,
        *,
        workspace: str | None = None,
        run_id: str | None = None,
        pinned: bool = False,
        schemas: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "spec": spec,
            "input": run_input if run_input is not None else {},
            "pinned": pinned,
        }
        if workspace is not None:
            body["workspace"] = workspace
        if run_id is not None:
            body["run_id"] = run_id
        if schemas is not None:
            body["schemas"] = schemas
        return self._request("POST", "/v1/runs", json_body=body)

    def list_runs(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        res = self._request("GET", "/v1/runs", params=params)
        return list(res.get("runs", []))

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/runs/{run_id}")

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/runs/{run_id}/cancel")

    def resume_run(self, run_id: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/runs/{run_id}/resume")

    def resolve_node(
        self,
        run_id: str,
        node_id: str,
        action: str,
        *,
        comment: str | None = None,
        output: Any = None,
        iteration: int = 1,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"action": action, "iteration": iteration}
        if comment is not None:
            body["comment"] = comment
        if output is not None:
            body["output"] = output
        return self._request("POST", f"/v1/runs/{run_id}/nodes/{node_id}/resolve", json_body=body)

    def get_events(
        self,
        run_id: str | None = None,
        *,
        after: int = 0,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        path = f"/v1/runs/{run_id}/events" if run_id else "/v1/events"
        res = self._request("GET", path, params={"after": after, "limit": limit})
        return list(res.get("events", []))

    def stream_events(
        self,
        run_id: str | None = None,
        *,
        last_event_id: int = 0,
    ) -> Iterator[dict[str, Any]]:
        """Connects to the SSE event stream with Last-Event-ID and trust_env=False."""
        info, raw_token = self._resolve_connection()
        base_url = f"http://{info.host}:{info.port}"
        path = f"/v1/runs/{run_id}/stream" if run_id else "/v1/events/stream"
        headers = {
            "Authorization": f"Bearer {raw_token}",
            "Accept": "text/event-stream",
            "Last-Event-ID": str(last_event_id),
        }

        try:
            with httpx.Client(base_url=base_url, timeout=None, trust_env=False) as client:
                with client.stream("GET", path, headers=headers) as resp:
                    if resp.status_code >= 400:
                        raw_err = resp.read().decode("utf-8", errors="replace")
                        raise ControlApiError(resp.status_code, f"http_{resp.status_code}", raw_err)

                    for line in resp.iter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str:
                                yield json.loads(data_str)
        except httpx.HTTPError as exc:
            raise DaemonUnavailableError(f"SSE stream connection lost: {exc}") from exc

    def get_payload(self, payload_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/payloads/{payload_id}")

    def reload_mcp(self) -> dict[str, Any]:
        return self._request("POST", "/v1/mcp/reload")

    def reload_secrets(self, credentials_ref: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if credentials_ref:
            body["credentials_ref"] = credentials_ref
        return self._request("POST", "/v1/secrets/reload", json_body=body)

    def approve_run(
        self,
        run_id: str,
        *,
        node_id: str | None = None,
        comment: str | None = None,
        feedback: str | None = None,
        modified_args: dict[str, Any] | None = None,
        iteration: int = 1,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"iteration": iteration}
        if node_id is not None:
            body["node_id"] = node_id
        if comment is not None:
            body["comment"] = comment
        if feedback is not None:
            body["feedback"] = feedback
        if modified_args is not None:
            body["modified_args"] = modified_args
        return self._request("POST", f"/v1/runs/{run_id}/approve", json_body=body)

    def reject_run(
        self,
        run_id: str,
        *,
        node_id: str | None = None,
        comment: str | None = None,
        iteration: int = 1,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"iteration": iteration}
        if node_id is not None:
            body["node_id"] = node_id
        if comment is not None:
            body["comment"] = comment
        return self._request("POST", f"/v1/runs/{run_id}/reject", json_body=body)

    def list_clients(self) -> list[dict[str, Any]]:
        res = self._request("GET", "/v1/clients")
        return list(res.get("clients", []))

    def add_client(self, client_name: str, *, overwrite: bool = False) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/clients",
            json_body={"client_name": client_name, "overwrite": overwrite},
        )

    def revoke_client(self, client_name: str, *, force: bool = False) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/v1/clients/{client_name}/revoke",
            json_body={"force": force},
        )

    def list_episodes(self, *, workspace: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if workspace:
            params["workspace"] = str(Path(workspace).resolve())
        res = self._request("GET", "/v1/memory/episodes", params=params)
        return list(res.get("episodes", []))

    def list_skills(
        self,
        *,
        workspace: str | None = None,
        profile: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if workspace:
            params["workspace"] = str(Path(workspace).resolve())
        if profile:
            params["profile"] = profile
        res = self._request("GET", "/v1/memory/skills", params=params)
        return list(res.get("skills", []))

    def add_skill(
        self,
        slug: str,
        title: str,
        content: str,
        *,
        workspace: str | None = None,
        profile: str = "",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "slug": slug,
            "title": title,
            "content": content,
            "profile": profile,
        }
        if workspace:
            body["workspace"] = str(Path(workspace).resolve())
        return self._request("POST", "/v1/memory/skills", json_body=body)

    def remove_skill(self, slug: str, *, workspace: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if workspace:
            params["workspace"] = str(Path(workspace).resolve())
        return self._request("DELETE", f"/v1/memory/skills/{slug}", params=params)