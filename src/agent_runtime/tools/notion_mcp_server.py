from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]

NOTION_API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2025-09-03"
MAX_PAGE_TEXT = 20_000

server = MCPServer(name="notion_workspace", version="1.0.0")


def _headers() -> dict[str, str]:
    token = os.environ.get("NOTION_TOKEN", "").strip()
    if not token:
        raise ToolError("NOTION_AUTH_REQUIRED: Save a Notion integration token as 'notion_api_token' in the runtime keyring.")
    return {
        "Authorization": f"Bearer {token}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


async def _request(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=25.0, follow_redirects=False) as client:
            response = await client.request(
                method,
                f"{NOTION_API_BASE}{path}",
                headers=_headers(),
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise ToolError(f"NOTION_NETWORK_ERROR: {exc}") from exc
    try:
        data = response.json()
    except Exception:
        data = {"message": response.text[:1000]}
    if response.status_code >= 400:
        message = data.get("message") if isinstance(data, dict) else str(data)
        raise ToolError(f"NOTION_API_ERROR ({response.status_code}): {message}")
    return data if isinstance(data, dict) else {"result": data}


def _plain_text(block: dict[str, Any]) -> str:
    block_type = str(block.get("type") or "")
    typed = block.get(block_type)
    if not isinstance(typed, dict):
        return ""
    rich_text = typed.get("rich_text") or typed.get("title") or []
    if not isinstance(rich_text, list):
        return ""
    pieces: list[str] = []
    for part in rich_text:
        if not isinstance(part, dict):
            continue
        text_obj = part.get("text")
        fallback = text_obj.get("content", "") if isinstance(text_obj, dict) else ""
        pieces.append(str(part.get("plain_text") or fallback))
    return "".join(pieces)


def _page_title(page: dict[str, Any]) -> str:
    props = page.get("properties")
    if isinstance(props, dict):
        for prop in props.values():
            if isinstance(prop, dict) and prop.get("type") == "title":
                return _plain_text({"type": "title", "title": prop.get("title", [])})
    return _plain_text({"type": "title", "title": page.get("title", [])})


@server.tool("search")
async def search(query: str, page_size: int = 8) -> str:
    """Search pages and databases shared with the configured Notion integration."""
    q = query.strip()
    if not q:
        raise ToolError("INVALID_QUERY: query cannot be empty")
    data = await _request("POST", "/search", {"query": q, "page_size": max(1, min(20, int(page_size)))})
    results = []
    for item in data.get("results", []):
        if not isinstance(item, dict):
            continue
        title = _page_title(item)
        results.append({"id": item.get("id"), "object": item.get("object"), "title": title, "url": item.get("url"), "last_edited_time": item.get("last_edited_time")})
    return json.dumps({"query": q, "results": results}, ensure_ascii=False)


@server.tool("get_page")
async def get_page(page_id: str, max_chars: int = 12_000) -> str:
    """Read a page and its first level of block content."""
    page = await _request("GET", f"/pages/{page_id.strip()}")
    children = await _request("GET", f"/blocks/{page_id.strip()}/children?page_size=100")
    blocks = children.get("results", [])
    lines = [_plain_text(block) for block in blocks if isinstance(block, dict)]
    text = "\n".join(line for line in lines if line)
    cap = max(500, min(MAX_PAGE_TEXT, int(max_chars)))
    return json.dumps({"page": {"id": page.get("id"), "url": page.get("url"), "title": _page_title(page)}, "content": text[:cap]}, ensure_ascii=False)


@server.tool("create_page")
async def create_page(parent_page_id: str, title: str, content: str) -> str:
    """Create a new child page under a shared parent page; does not modify existing pages."""
    clean_title = title.strip()
    if not parent_page_id.strip() or not clean_title:
        raise ToolError("INVALID_ARGUMENT: parent_page_id and title are required")
    chunks = [line[:1800] for line in content[:MAX_PAGE_TEXT].splitlines() if line.strip()]
    blocks = [
        {"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"type": "text", "text": {"content": line}}]}}
        for line in chunks[:80]
    ]
    page = await _request(
        "POST",
        "/pages",
        {
            "parent": {"type": "page_id", "page_id": parent_page_id.strip()},
            "properties": {"title": {"type": "title", "title": [{"type": "text", "text": {"content": clean_title[:1800]}}]}},
            "children": blocks,
        },
    )
    return json.dumps({"id": page.get("id"), "url": page.get("url"), "title": clean_title, "created": True}, ensure_ascii=False)


def main() -> None:
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()
