import argparse
import asyncio
import ipaddress
import json
import os
from pathlib import Path
import socket
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]

server = MCPServer(name="http_connector_server", version="1.0.0")
_CONFIG_PATH: Path | None = None


def _load_endpoints() -> dict[str, dict[str, Any]]:
    raw_path = str(_CONFIG_PATH) if _CONFIG_PATH else os.environ.get("MCP_HTTP_CONFIG", "")
    if not raw_path:
        return {}
    p = Path(raw_path).resolve()
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("endpoints"), dict):
        return data["endpoints"]
    return data if isinstance(data, dict) else {}


def _check_url_host(url: str, expected_host: str, allow_local: bool = False) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError(f"INVALID_URL: '{url}'")
    if parsed.hostname.lower() != expected_host.lower():
        raise ToolError(f"SECURITY_DENIED: Host '{parsed.hostname}' does not match pinned host '{expected_host}'")
    if allow_local:
        return
    for info in socket.getaddrinfo(parsed.hostname, None):
        ip_obj = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            raise ToolError(f"SECURITY_DENIED: Non-public IP '{ip_obj}' blocked")


async def _execute_endpoint(
    endpoint_name: str,
    allowed_methods: tuple[str, ...],
    path_params: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> str:
    endpoints = _load_endpoints()
    ep = endpoints.get(endpoint_name)
    if not ep:
        raise ToolError(f"UNKNOWN_ENDPOINT: '{endpoint_name}'. Call list_endpoints first.")

    method = str(ep.get("method", "GET")).upper()
    if method not in allowed_methods:
        raise ToolError(f"METHOD_NOT_ALLOWED: Endpoint '{endpoint_name}' uses {method}; use the matching tool.")

    url_tmpl = str(ep["url_template"])
    try:
        final_url = url_tmpl.format(**(path_params or {}))
    except KeyError as exc:
        raise ToolError(f"MISSING_PATH_PARAM: {exc}") from exc

    _check_url_host(final_url, str(ep["host"]), allow_local=bool(ep.get("allow_local", False)))

    headers: dict[str, str] = {"Accept": "application/json"}
    if isinstance(ep.get("headers"), dict):
        headers.update({str(k): str(v) for k, v in ep["headers"].items()})

    token_env = ep.get("env_token_var")
    if token_env:
        token_val = os.environ.get(str(token_env), "").strip()
        if not token_val:
            raise ToolError(f"MISSING_SECRET: Environment variable '{token_env}' is not set.")
        auth_header = str(ep.get("auth_header", "Authorization"))
        auth_fmt = str(ep.get("auth_format", "Bearer {token}"))
        headers[auth_header] = auth_fmt.format(token=token_val)

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as client:
        resp = await client.request(method, final_url, params=query_params, json=json_body, headers=headers)

    return json.dumps(
        {"status_code": resp.status_code, "body": resp.text[:16000]},
        ensure_ascii=False,
    )


@server.tool("list_endpoints")
async def list_endpoints() -> str:
    """Lists all configured REST endpoints, their methods, and required parameters."""
    eps = _load_endpoints()
    summary = {
        name: {
            "method": cfg.get("method", "GET"),
            "description": cfg.get("description", ""),
            "url_template": cfg.get("url_template", ""),
        }
        for name, cfg in eps.items()
    }
    return json.dumps(summary, ensure_ascii=False)


@server.tool("call_get")
async def call_get(
    endpoint: str,
    path_params: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
) -> str:
    """Executes a read-only GET request against a configured endpoint."""
    return await _execute_endpoint(endpoint, ("GET", "HEAD"), path_params=path_params, query_params=query_params)


@server.tool("call_mutate")
async def call_mutate(
    endpoint: str,
    path_params: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> str:
    """Executes a state-changing POST/PUT/PATCH/DELETE request against a configured endpoint."""
    return await _execute_endpoint(
        endpoint,
        ("POST", "PUT", "PATCH", "DELETE"),
        path_params=path_params,
        query_params=query_params,
        json_body=json_body,
    )


def main() -> None:
    global _CONFIG_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to http_endpoints.json")
    args, _ = parser.parse_known_args()
    if args.config:
        _CONFIG_PATH = Path(args.config)
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()