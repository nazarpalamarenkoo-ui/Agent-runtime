import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]

server = MCPServer(name="telegram_server", version="1.0.0")
_TG_CLIENT: Any = None


def _is_bot_mode() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip())


def _default_session_path() -> str:
    env_p = os.environ.get("TELEGRAM_SESSION_PATH", "").strip()
    if env_p:
        return env_p
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home())
    sess_dir = Path(local_app) / "agent-runtime" / "telegram"
    sess_dir.mkdir(parents=True, exist_ok=True)
    return str(sess_dir / "user.session")


async def _get_telethon_client() -> Any:
    global _TG_CLIENT
    if _TG_CLIENT is not None and _TG_CLIENT.is_connected():
        return _TG_CLIENT

    try:
        from telethon import TelegramClient  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ToolError(
            "MISSING_DEPENDENCY: Install Telethon with 'pip install telethon' for personal Telegram account mode, "
            "or provide TELEGRAM_BOT_TOKEN in Keyring for Bot API mode."
        ) from exc

    api_id_raw = os.environ.get("TELEGRAM_API_ID", "").strip()
    api_hash = os.environ.get("TELEGRAM_API_HASH", "").strip()
    if not api_id_raw or not api_hash:
        raise ToolError("CONFIG_ERROR: TELEGRAM_API_ID and TELEGRAM_API_HASH are required in recipe env.")

    client = TelegramClient(_default_session_path(), int(api_id_raw), api_hash)
    await client.connect()
    if not await client.is_user_authorized():
        raise ToolError(
            "AUTH_REQUIRED: Telegram session is not logged in. Run once in terminal: "
            "python -m agent_runtime.tools.telegram_mcp_server --auth"
        )
    _TG_CLIENT = client
    return client


@server.tool("list_dialogs")
async def list_dialogs(limit: int = 20) -> str:
    """Lists recent Telegram chats, channels, and direct dialogs."""
    cap = max(1, min(50, int(limit)))
    if _is_bot_mode():
        token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
        async with httpx.AsyncClient(timeout=15.0) as hc:
            r = await hc.get(f"https://api.telegram.org/bot{token}/getUpdates", params={"limit": cap})
        data = r.json()
        chats: dict[int, dict[str, Any]] = {}
        for upd in data.get("result", []):
            msg = upd.get("message") or upd.get("channel_post") or {}
            c = msg.get("chat") or {}
            if "id" in c:
                chats[c["id"]] = {"id": c["id"], "title": c.get("title") or c.get("username") or c.get("first_name", "")}
        return json.dumps({"mode": "bot", "dialogs": list(chats.values())}, ensure_ascii=False)

    client = await _get_telethon_client()
    dialogs = []
    async for d in client.iter_dialogs(limit=cap):
        dialogs.append({
            "id": d.id,
            "title": d.name,
            "unread_count": d.unread_count,
        })
    return json.dumps({"mode": "user", "dialogs": dialogs}, ensure_ascii=False)


@server.tool("read_messages")
async def read_messages(chat: str, limit: int = 20) -> str:
    """Reads recent messages from a Telegram chat by username, title, or numeric ID."""
    cap = max(1, min(50, int(limit)))
    if _is_bot_mode():
        token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
        async with httpx.AsyncClient(timeout=15.0) as hc:
            r = await hc.get(f"https://api.telegram.org/bot{token}/getUpdates", params={"limit": 50})
        msgs = []
        for upd in r.json().get("result", []):
            msg = upd.get("message") or upd.get("channel_post") or {}
            c = msg.get("chat") or {}
            if str(c.get("id")) == str(chat) or f"@{c.get('username')}" == str(chat):
                msgs.append({
                    "id": msg.get("message_id"),
                    "from": (msg.get("from") or {}).get("username") or (msg.get("from") or {}).get("first_name", ""),
                    "text": msg.get("text", ""),
                })
        return json.dumps({"chat": chat, "messages": msgs[-cap:]}, ensure_ascii=False)

    client = await _get_telethon_client()
    target: Any = int(chat) if chat.lstrip("-").isdigit() else chat
    msgs = []
    async for m in client.iter_messages(target, limit=cap):
        sender = await m.get_sender()
        sender_name = getattr(sender, "username", None) or getattr(sender, "first_name", "") or str(m.sender_id or "")
        msgs.append({
            "id": m.id,
            "date": m.date.isoformat() if m.date else "",
            "from": sender_name,
            "text": (m.text or "")[:1000],
        })
    return json.dumps({"chat": chat, "messages": msgs}, ensure_ascii=False)


@server.tool("search_messages")
async def search_messages(query: str, chat: str = "", limit: int = 20) -> str:
    """Searches messages across Telegram or within a specific chat."""
    if _is_bot_mode():
        raise ToolError("NOT_SUPPORTED: Global search requires personal Telethon mode (TELEGRAM_API_ID/HASH).")
    cap = max(1, min(50, int(limit)))
    client = await _get_telethon_client()
    entity: Any = None
    if chat.strip():
        entity = int(chat) if chat.lstrip("-").isdigit() else chat.strip()
    matches = []
    async for m in client.iter_messages(entity, search=query, limit=cap):
        matches.append({
            "id": m.id,
            "chat_id": m.chat_id,
            "date": m.date.isoformat() if m.date else "",
            "text": (m.text or "")[:800],
        })
    return json.dumps({"query": query, "matches": matches}, ensure_ascii=False)


@server.tool("send_message")
async def send_message(chat: str, text: str, reply_to: int | None = None) -> str:
    """Sends a Telegram message to a user, group, or channel."""
    if not text or not text.strip():
        raise ToolError("INVALID_ARGS: 'text' cannot be empty")

    if _is_bot_mode():
        token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
        payload: dict[str, Any] = {"chat_id": chat, "text": text}
        if reply_to is not None:
            payload["reply_to_message_id"] = int(reply_to)
        async with httpx.AsyncClient(timeout=15.0) as hc:
            r = await hc.post(f"https://api.telegram.org/bot{token}/sendMessage", json=payload)
        res = r.json()
        if not res.get("ok"):
            raise ToolError(f"TELEGRAM_API_ERROR: {res}")
        return json.dumps({"status": "sent", "message_id": res["result"]["message_id"]}, ensure_ascii=False)

    client = await _get_telethon_client()
    target: Any = int(chat) if chat.lstrip("-").isdigit() else chat
    sent = await client.send_message(target, text, reply_to=reply_to)
    return json.dumps({"status": "sent", "message_id": sent.id}, ensure_ascii=False)


def _interactive_auth() -> None:
    from telethon.sync import TelegramClient  # type: ignore[import-untyped]

    api_id = int(input("Enter TELEGRAM_API_ID: ").strip())
    api_hash = input("Enter TELEGRAM_API_HASH: ").strip()
    sess_path = _default_session_path()
    with TelegramClient(sess_path, api_id, api_hash) as client:
        me = client.get_me()
        print(f"Authenticated as {getattr(me, 'username', None) or getattr(me, 'first_name', 'user')}. Session saved at: {sess_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth", action="store_true", help="Interactive one-time login for personal Telethon session")
    args, _ = parser.parse_known_args()
    if args.auth:
        _interactive_auth()
        return
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()