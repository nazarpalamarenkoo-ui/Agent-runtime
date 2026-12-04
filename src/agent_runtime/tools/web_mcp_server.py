import asyncio
from html.parser import HTMLParser
import ipaddress
import json
import re
import socket
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse

import httpx
from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]
    
import functools
import http.server
import os
from pathlib import Path
import threading

_PW_STATE: dict[str, Any] = {
    "pw": None,
    "browser": None,
    "page": None,
    "elements": {},
    "console_errors": [],
    "network_errors": [],
    "local_server_port": None,
}

server = MCPServer(name="web_browser_server", version="1.0.0")

MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024
MAX_TEXT_CHARS = 16_000
DEFAULT_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AgentRuntime/1.0"


def _check_ssrf_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError(f"SECURITY_DENIED: Invalid or unsupported URL scheme '{raw_url}'. Only http/https allowed.")
    if parsed.username or parsed.password:
        raise ToolError("SECURITY_DENIED: Embedded credentials in URL are forbidden.")

    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ToolError(f"SECURITY_DENIED: Access to local host '{host}' is blocked by SSRF policy.")

    try:
        addr_infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ToolError(f"DNS_ERROR: Could not resolve host '{host}': {exc}") from exc

    if not addr_infos:
        raise ToolError(f"DNS_ERROR: Host '{host}' resolved to no addresses.")

    for info in addr_infos:
        ip_str = info[4][0].split("%", 1)[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ToolError(
                f"SECURITY_DENIED: Host '{host}' resolves to non-public IP '{ip_str}' (blocked by SSRF policy)."
            )
    return raw_url.strip()


class _CleanTextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._current_href: str | None = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg", "iframe"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section", "article"):
            self._chunks.append("\n")
        if t == "a":
            attr_map = dict(attrs)
            href = (attr_map.get("href") or "").strip()
            if href and not href.startswith(("#", "javascript:")):
                self._current_href = href
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg", "iframe"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "a" and self._current_href is not None:
            label = " ".join("".join(self._link_text).split())
            if label:
                self._chunks.append(f" [{label}]({self._current_href}) ")
            self._current_href = None
            self._link_text = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._current_href is not None:
            self._link_text.append(data)
        else:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        clean_lines = [ln for ln in lines if ln]
        return "\n".join(clean_lines)


async def _ssrf_safe_get(url: str, timeout: float = 20.0) -> httpx.Response:
    current_url = _check_ssrf_url(url)
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        headers={"User-Agent": DEFAULT_UA},
    ) as client:
        for _ in range(5):
            resp = await client.get(current_url)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    break
                next_url = urljoin(current_url, loc)
                current_url = _check_ssrf_url(next_url)
                continue
            return resp
    raise ToolError("HTTP_ERROR: Too many redirects")


@server.tool("fetch_page")
async def fetch_page(url: str, max_chars: int = 12000) -> str:
    """Fetches a public web page or JSON endpoint with SSRF protection and extracts clean readable text."""
    cap = max(500, min(MAX_TEXT_CHARS, int(max_chars)))
    try:
        resp = await _ssrf_safe_get(url)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"FETCH_ERROR: {exc}") from exc

    if resp.status_code >= 400:
        raise ToolError(f"HTTP_{resp.status_code}: Failed fetching '{url}'")

    raw_bytes = resp.content[:MAX_DOWNLOAD_BYTES]
    ct = resp.headers.get("content-type", "").lower()
    text_body = raw_bytes.decode("utf-8", errors="replace")

    if "application/json" in ct:
        out = text_body[:cap]
    else:
        parser = _CleanTextHTMLParser()
        parser.feed(text_body)
        out = parser.get_text()[:cap]

    return json.dumps(
        {"url": str(resp.url), "status_code": resp.status_code, "content": out},
        ensure_ascii=False,
    )


class _DDGSearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._cur_url = attr_map.get("href") or ""
            self._cur_title = []
        elif tag in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif tag in ("a", "div", "span") and self._in_snippet:
            self._in_snippet = False
            title = " ".join("".join(self._cur_title).split())
            snippet = " ".join("".join(self._cur_snippet).split())
            if title and self._cur_url:
                self.results.append({"title": title, "url": self._cur_url, "snippet": snippet})

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


@server.tool("search_web")
async def search_web(query: str, max_results: int = 8) -> str:
    """Searches the web and returns top titles, URLs, and snippets."""
    if not query or not query.strip():
        raise ToolError("INVALID_QUERY: 'query' cannot be empty")
    limit = max(1, min(15, int(max_results)))
    search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query.strip())}"

    try:
        resp = await _ssrf_safe_get(search_url)
    except Exception as exc:
        raise ToolError(f"SEARCH_ERROR: {exc}") from exc

    parser = _DDGSearchParser()
    parser.feed(resp.text)
    return json.dumps({"query": query, "results": parser.results[:limit]}, ensure_ascii=False)


async def _ensure_browser_page() -> Any:
    if _PW_STATE["page"] is not None:
        return _PW_STATE["page"]
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise ToolError(
            "MISSING_DEPENDENCY: Install Playwright first with 'pip install playwright && playwright install chromium'."
        ) from exc

    pw = await async_playwright().start()
    browser = await pw.chromium.launch(headless=True)
    context = await browser.new_context(user_agent=DEFAULT_UA)
    page = await context.new_page()

    page.on(
        "pageerror",
        lambda exc: _PW_STATE["console_errors"].append(f"[Uncaught PageError]: {exc}"),
    )
    page.on(
        "console",
        lambda msg: _PW_STATE["console_errors"].append(f"[Console {msg.type.upper()}]: {msg.text}")
        if msg.type in ("error", "warning")
        else None,
    )
    page.on(
        "requestfailed",
        lambda req: _PW_STATE["network_errors"].append(
            f"[Network Failed]: {req.method} {req.url} ({req.failure})"
        ),
    )
    page.on(
        "response",
        lambda res: _PW_STATE["network_errors"].append(
            f"[HTTP {res.status}]: {res.url}"
        )
        if res.status >= 400
        else None,
    )

    _PW_STATE["pw"] = pw
    _PW_STATE["browser"] = browser
    _PW_STATE["page"] = page
    return page


async def _collect_page_snapshot(page: Any) -> dict[str, Any]:
    data = await page.evaluate(
        """() => {
            const els = [];
            const layout_warnings = [];
            let idx = 1;
            const vw = window.innerWidth || 1280;
            const nodes = document.querySelectorAll('a, button, input, textarea, select');
            for (const el of nodes) {
                const rect = el.getBoundingClientRect();
                const label = (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || el.name || '').trim().slice(0, 80);
                if (rect.width <= 0 || rect.height <= 0) {
                    if (label) layout_warnings.push(`Interactive <${el.tagName.toLowerCase()}> '${label}' has 0x0 size (hidden/collapsed).`);
                    continue;
                }
                if (rect.right > vw + 12 || rect.left < -12) {
                    layout_warnings.push(`Element <${el.tagName.toLowerCase()}> '${label}' overflows viewport horizontally (left=${Math.round(rect.left)}, right=${Math.round(rect.right)}, viewport=${vw}).`);
                }
                el.setAttribute('data-ar-id', String(idx));
                const tag = el.tagName.toLowerCase();
                els.push({id: idx, tag, type: el.type || '', label});
                idx += 1;
                if (els.length >= 60) break;
            }
            for (const img of document.querySelectorAll('img')) {
                if (img.complete && img.naturalWidth === 0) {
                    layout_warnings.push(`Broken <img>: src='${img.getAttribute('src') || ''}' failed to load.`);
                }
            }
            const text = (document.body ? document.body.innerText : '').replace(/\\n{3,}/g, '\\n\\n').slice(0, 8000);
            if (!text.trim() && els.length === 0) {
                layout_warnings.push('BLANK PAGE WARNING: document.body has no visible text or interactive elements (check console_errors for JS crash).');
            }
            return {title: document.title, url: location.href, elements: els, layout_warnings: layout_warnings.slice(0, 15), text};
        }"""
    )
    data["console_errors"] = list(_PW_STATE["console_errors"][-25:])
    data["network_errors"] = list(_PW_STATE["network_errors"][-20:])
    return data

def _ensure_local_workspace_server(workspace_root: Path) -> int:
    if _PW_STATE["local_server_port"] is not None:
        return int(_PW_STATE["local_server_port"])

    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(workspace_root),
    )

    class _QuietServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    httpd = _QuietServer(("127.0.0.1", 0), handler)
    port = int(httpd.server_address[1])
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    _PW_STATE["local_server_port"] = port
    return port


@server.tool("preview_workspace")
async def preview_workspace(entry_path: str = "frontend/index.html", wait_ms: int = 1500) -> str:
    """Starts a local preview server for the current workspace, opens entry_path in a real headless Chromium browser, and returns rendered DOM elements + any JS console or network errors!"""
    ws_str = os.environ.get("MCP_WORKSPACE_ROOT", "").strip()
    if not ws_str:
        raise ToolError("CONFIG_ERROR: MCP_WORKSPACE_ROOT is not set; set working_dir='workspace' on 'web' recipe.")
    ws_root = Path(ws_str).resolve()
    clean_rel = entry_path.strip().lstrip("/")
    target_file = (ws_root / clean_rel).resolve()
    if not target_file.is_relative_to(ws_root) or not target_file.is_file():
        raise ToolError(f"FILE_NOT_FOUND: '{clean_rel}' does not exist in workspace '{ws_root}'.")

    port = _ensure_local_workspace_server(ws_root)
    _PW_STATE["console_errors"].clear()
    _PW_STATE["network_errors"].clear()

    page = await _ensure_browser_page()
    local_url = f"http://127.0.0.1:{port}/{clean_rel}"
    await page.goto(local_url, wait_until="domcontentloaded", timeout=20000)
    await page.wait_for_timeout(max(200, min(10000, int(wait_ms))))
    snap = await _collect_page_snapshot(page)
    return json.dumps(snap, ensure_ascii=False)

@server.tool("browser_open")
async def browser_open(url: str, wait_ms: int = 1500) -> str:
    """Opens a URL in a real Chromium browser (handles SPAs/JS) and returns a numbered interactive element map + text."""
    safe_url = _check_ssrf_url(url)
    page = await _ensure_browser_page()
    await page.goto(safe_url, wait_until="domcontentloaded", timeout=30000)
    await page.wait_for_timeout(max(0, min(10000, int(wait_ms))))
    snap = await _collect_page_snapshot(page)
    return json.dumps(snap, ensure_ascii=False)


@server.tool("browser_snapshot")
async def browser_snapshot() -> str:
    """Returns the current browser page title, URL, visible text, and numbered interactive elements."""
    page = await _ensure_browser_page()
    snap = await _collect_page_snapshot(page)
    return json.dumps(snap, ensure_ascii=False)


@server.tool("browser_act")
async def browser_act(action: str, element_id: int | None = None, text: str = "") -> str:
    """Interacts with an element on the current browser page using its numeric ID from browser_open/browser_snapshot."""
    page = await _ensure_browser_page()
    act = action.strip().lower()

    if act in ("click", "fill"):
        if element_id is None:
            raise ToolError(f"INVALID_ARGS: 'element_id' is required for action='{act}'")
        locator = page.locator(f'[data-ar-id="{int(element_id)}"]').first
        if act == "click":
            await locator.click(timeout=10000)
        else:
            await locator.fill(text, timeout=10000)
    elif act == "press_enter":
        await page.keyboard.press("Enter")
    elif act == "scroll_down":
        await page.mouse.wheel(0, 800)
    elif act == "scroll_up":
        await page.mouse.wheel(0, -800)
    elif act == "back":
        await page.go_back(timeout=15000)
    else:
        raise ToolError(f"INVALID_ACTION: Unsupported action '{action}'")

    await page.wait_for_timeout(1000)
    snap = await _collect_page_snapshot(page)
    return json.dumps(snap, ensure_ascii=False)


@server.tool("browser_open_local")
async def browser_open_local(port: int, path: str = "/") -> str:
    """Opens a live local dev server (127.0.0.1:<port>) in headless Chromium for UI/frontend verification."""
    p_int = int(port)
    if p_int < 1024 or p_int > 65535:
        raise ToolError(f"SECURITY_DENIED: Local preview port must be in 1024..65535, got {p_int}.")
    rel = (path or "/").strip()
    if not rel.startswith("/"):
        rel = "/" + rel
    target_url = f"http://127.0.0.1:{p_int}{rel}"

    page = await _ensure_browser_page()
    _PW_STATE["console_errors"].clear()
    _PW_STATE["network_errors"].clear()
    await page.goto(target_url, wait_until="domcontentloaded", timeout=20000)
    await page.wait_for_timeout(1000)
    snap = await _collect_page_snapshot(page)
    return json.dumps(snap, ensure_ascii=False)


@server.tool("browser_screenshot")
async def browser_screenshot(filename: str = "screenshot.png", full_page: bool = False) -> str:
    """Captures a PNG screenshot of the active browser page into workspace ``assets/`` as an ArtifactRef."""
    import hashlib

    page = await _ensure_browser_page()
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (filename or "screenshot.png").strip())
    if not safe_name.lower().endswith(".png"):
        safe_name += ".png"

    ws_root = Path(os.getcwd()).resolve()
    assets_dir = (ws_root / "assets").resolve()
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_path = (assets_dir / safe_name).resolve()
    try:
        out_path.relative_to(ws_root)
    except ValueError as exc:
        raise ToolError("SECURITY_DENIED: Screenshot path escapes workspace.") from exc

    await page.screenshot(path=str(out_path), full_page=bool(full_page))
    raw_bytes = out_path.read_bytes()
    return json.dumps(
        {
            "ok": True,
            "kind": "image",
            "mime_type": "image/png",
            "relative_path": out_path.relative_to(ws_root).as_posix(),
            "size_bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        },
        ensure_ascii=False,
    )


@server.tool("browser_close")
async def browser_close() -> str:
    """Closes the headless browser and releases Chromium memory."""
    browser = _PW_STATE.get("browser")
    pw = _PW_STATE.get("pw")
    _PW_STATE["page"] = None
    _PW_STATE["browser"] = None
    _PW_STATE["pw"] = None
    if browser is not None:
        try:
            await browser.close()
        except Exception:
            pass
    if pw is not None:
        try:
            await pw.stop()
        except Exception:
            pass
    return json.dumps({"ok": True, "status": "closed"})


def main() -> None:
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()