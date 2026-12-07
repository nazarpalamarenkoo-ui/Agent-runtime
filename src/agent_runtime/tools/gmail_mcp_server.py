from __future__ import annotations

import asyncio
import base64
from email.message import EmailMessage
import json
import os
import secrets
import time
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse
import webbrowser

import httpx
from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"
KEYRING_SERVICE = "agent_runtime"
REFRESH_TOKEN_KEY = "gmail_oauth_refresh_token"
OAUTH_SCOPES = "https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.compose"
server = MCPServer(name="gmail_workspace", version="1.0.0")

_access_token = ""
_access_token_expires_at = 0.0


def _oauth_client() -> tuple[str, str]:
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ToolError("GMAIL_OAUTH_CONFIG_REQUIRED: Register Gmail first, then save google_oauth_client_id and google_oauth_client_secret under MCP & Secrets and register Gmail again to bind them.")
    return client_id, client_secret


def _get_refresh_token() -> str | None:
    try:
        import keyring
        return keyring.get_password(KEYRING_SERVICE, REFRESH_TOKEN_KEY)
    except Exception:
        return None


def _save_refresh_token(token: str) -> None:
    try:
        import keyring
        keyring.set_password(KEYRING_SERVICE, REFRESH_TOKEN_KEY, token)
    except Exception as exc:
        raise ToolError(f"GMAIL_KEYRING_ERROR: Could not securely store the OAuth refresh token: {exc}") from exc


async def _first_authorization(client_id: str, client_secret: str) -> str:
    loop = asyncio.get_running_loop()
    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(__import__("hashlib").sha256(verifier.encode()).digest()).decode().rstrip("=")
    auth_code: asyncio.Future[str] = loop.create_future()
    callback_error: asyncio.Future[str] = loop.create_future()

    async def receive_callback(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = (await reader.readline()).decode("ascii", errors="replace").strip()
            for _ in range(30):
                if not await reader.readline():
                    break
            target = request_line.split(" ")[1] if len(request_line.split(" ")) > 1 else "/"
            query = parse_qs(urlparse(target).query)
            returned_state = query.get("state", [""])[0]
            error = query.get("error", [""])[0]
            code = query.get("code", [""])[0]
            if error:
                if not callback_error.done():
                    callback_error.set_result(error)
                body = "Gmail authorization was denied. You can close this tab."
            elif returned_state != state or not code:
                body = "Invalid OAuth callback. You can close this tab."
            else:
                if not auth_code.done():
                    auth_code.set_result(code)
                body = "Gmail connected. You can close this tab and return to Agent Runtime."
            body_bytes = body.encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nConnection: close\r\nContent-Length: "
                + str(len(body_bytes)).encode("ascii") + b"\r\n\r\n" + body_bytes
            )
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    oauth_server = await asyncio.start_server(receive_callback, "127.0.0.1", 0)
    port = int(oauth_server.sockets[0].getsockname()[1])
    redirect_uri = f"http://127.0.0.1:{port}/oauth2callback"
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": OAUTH_SCOPES,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    auth_url = f"{GOOGLE_AUTH_URL}?{urlencode(params)}"
    opened = webbrowser.open(auth_url)
    if not opened:
        oauth_server.close()
        await oauth_server.wait_closed()
        raise ToolError(f"GMAIL_OAUTH_BROWSER_REQUIRED: Open this URL to connect Gmail: {auth_url}")
    try:
        async with asyncio.timeout(240):
            done, _ = await asyncio.wait((auth_code, callback_error), return_when=asyncio.FIRST_COMPLETED)
            if callback_error in done:
                raise ToolError(f"GMAIL_OAUTH_DENIED: {callback_error.result()}")
            code = auth_code.result()
    except TimeoutError as exc:
        raise ToolError("GMAIL_OAUTH_TIMEOUT: Authorization was not completed within four minutes.") from exc
    finally:
        oauth_server.close()
        await oauth_server.wait_closed()

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
    if response.status_code >= 400:
        raise ToolError(f"GMAIL_OAUTH_TOKEN_ERROR ({response.status_code}): {response.text[:600]}")
    token_data = response.json()
    refresh_token = str(token_data.get("refresh_token") or "")
    if not refresh_token:
        refresh_token = _get_refresh_token() or ""
    if not refresh_token:
        raise ToolError("GMAIL_OAUTH_NO_REFRESH_TOKEN: Google did not return a refresh token; revoke the app grant and authorize again.")
    _save_refresh_token(refresh_token)
    return str(token_data.get("access_token") or "")


async def _get_access_token() -> str:
    global _access_token, _access_token_expires_at
    if _access_token and time.time() < _access_token_expires_at - 60:
        return _access_token
    client_id, client_secret = _oauth_client()
    refresh_token = _get_refresh_token()
    if not refresh_token:
        _access_token = await _first_authorization(client_id, client_secret)
        _access_token_expires_at = time.time() + 3000
        if _access_token:
            return _access_token
        refresh_token = _get_refresh_token()
    if not refresh_token:
        raise ToolError("GMAIL_AUTH_REQUIRED: OAuth completed without a stored refresh token.")
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            GOOGLE_TOKEN_URL,
            data={"client_id": client_id, "client_secret": client_secret, "refresh_token": refresh_token, "grant_type": "refresh_token"},
        )
    if response.status_code >= 400:
        raise ToolError(f"GMAIL_TOKEN_REFRESH_ERROR ({response.status_code}): {response.text[:600]}")
    token_data = response.json()
    _access_token = str(token_data.get("access_token") or "")
    _access_token_expires_at = time.time() + float(token_data.get("expires_in", 3600))
    if not _access_token:
        raise ToolError("GMAIL_TOKEN_REFRESH_ERROR: Google returned no access token.")
    return _access_token


async def _gmail_request(method: str, path: str, *, params: dict[str, Any] | None = None, body: dict[str, Any] | None = None) -> dict[str, Any]:
    token = await _get_access_token()
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.request(
                method,
                f"{GMAIL_API}{path}",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                params=params,
                json=body,
            )
    except httpx.HTTPError as exc:
        raise ToolError(f"GMAIL_NETWORK_ERROR: {exc}") from exc
    try:
        data = response.json()
    except Exception:
        data = {"message": response.text[:800]}
    if response.status_code >= 400:
        message = data.get("error", {}).get("message", "") if isinstance(data, dict) else str(data)
        raise ToolError(f"GMAIL_API_ERROR ({response.status_code}): {message}")
    return data if isinstance(data, dict) else {"result": data}


def _decode_part(payload: dict[str, Any]) -> str:
    data = payload.get("body", {}).get("data")
    if data:
        try:
            return base64.urlsafe_b64decode(str(data) + "==").decode("utf-8", errors="replace")
        except Exception:
            return ""
    parts = payload.get("parts", [])
    return "\n".join(_decode_part(part) for part in parts if isinstance(part, dict))


@server.tool("search_emails")
async def search_emails(query: str, max_results: int = 8) -> str:
    """Search Gmail messages with standard Gmail query syntax; read-only."""
    q = query.strip()
    if not q:
        raise ToolError("INVALID_QUERY: query cannot be empty")
    data = await _gmail_request("GET", "/messages", params={"q": q, "maxResults": max(1, min(20, int(max_results)))})
    messages = data.get("messages", [])
    summaries = []
    for item in messages:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        msg = await _gmail_request("GET", f"/messages/{item['id']}", params={"format": "metadata", "metadataHeaders": ["From", "To", "Subject", "Date"]})
        headers = {str(h.get("name", "")).lower(): str(h.get("value", "")) for h in msg.get("payload", {}).get("headers", []) if isinstance(h, dict)}
        summaries.append({"id": msg.get("id"), "thread_id": msg.get("threadId"), "from": headers.get("from"), "to": headers.get("to"), "subject": headers.get("subject"), "date": headers.get("date"), "snippet": msg.get("snippet", "")})
    return json.dumps({"query": q, "messages": summaries}, ensure_ascii=False)


@server.tool("read_email")
async def read_email(message_id: str, max_chars: int = 10_000) -> str:
    """Read one message by id without changing mailbox state."""
    msg = await _gmail_request("GET", f"/messages/{message_id.strip()}", params={"format": "full"})
    headers = {str(h.get("name", "")).lower(): str(h.get("value", "")) for h in msg.get("payload", {}).get("headers", []) if isinstance(h, dict)}
    body = _decode_part(msg.get("payload", {}))[: max(500, min(20_000, int(max_chars)))]
    return json.dumps({"id": msg.get("id"), "thread_id": msg.get("threadId"), "from": headers.get("from"), "to": headers.get("to"), "subject": headers.get("subject"), "date": headers.get("date"), "snippet": msg.get("snippet"), "body": body}, ensure_ascii=False)


@server.tool("create_draft")
async def create_draft(to: str, subject: str, body: str) -> str:
    """Create a Gmail draft only. This adapter does not expose message sending."""
    if not to.strip() or not subject.strip() or not body.strip():
        raise ToolError("INVALID_ARGUMENT: to, subject, and body are required")
    email = EmailMessage()
    email["To"] = to.strip()
    email["Subject"] = subject.strip()
    email.set_content(body[:20_000])
    raw = base64.urlsafe_b64encode(email.as_bytes()).decode("ascii").rstrip("=")
    draft = await _gmail_request("POST", "/drafts", body={"message": {"raw": raw}})
    return json.dumps({"draft_id": draft.get("id"), "message_id": draft.get("message", {}).get("id"), "created": True, "sent": False}, ensure_ascii=False)


def main() -> None:
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()
