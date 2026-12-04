import ast
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
import zlib

from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    ToolError = RuntimeError  # type: ignore[misc,assignment]

from agent_runtime.common.redaction import redact_sensitive_text
from agent_runtime.mcp.job_object import WindowsJobObject
from agent_runtime.security.contracts import DenylistViolation, PathJailViolation
from agent_runtime.security.denylist import check_secret_denylist, is_path_in_denylist
from agent_runtime.security.guarded_command import validate_guarded_command
from agent_runtime.security.path_jail import (
    _is_reparse_point_or_symlink,
    is_git_internal_path,
    safe_open_read,
    safe_open_write,
    safe_resolve_path_within_workspace,
)

server = MCPServer(name="local_file_server", version="1.0.0")
ROOT_DIR_ENV = "MCP_WORKSPACE_ROOT"
RUNTIME_HOME_ENV = "MCP_RUNTIME_HOME"
MAX_FILE_READ_BYTES = 256 * 1024
MAX_FILE_WRITE_BYTES = 512 * 1024
MAX_LIST_DIR_ENTRIES = 500
_ALLOWED_SANDBOX_BINARIES = frozenset({
    "uv", "python", "python3", "pip", "pytest", "alembic", "ruff", "mypy",
    "node", "npm", "npx", "tsc", "vite", "vitest", "eslint",
    "docker", "docker-compose", "git", "curl",
})


def _get_roots() -> tuple[Path, Path | None]:
    root_str = os.environ.get(ROOT_DIR_ENV)
    if not root_str:
        raise ToolError(f"CONFIG_ERROR: Environment variable '{ROOT_DIR_ENV}' is strictly required.")
    root_path = Path(root_str).resolve()

    runtime_home_str = os.environ.get(RUNTIME_HOME_ENV)
    runtime_home_path = Path(runtime_home_str).resolve() if runtime_home_str else None
    return root_path, runtime_home_path


def _check_file_completeness(path: str, content: str) -> tuple[bool, str | None]:
    """Returns (is_token_truncated, optional_syntax_warning)."""
    if "# __TRUNCATED_BY_TOKEN_LIMIT__" in content:
        return True, "Generation hit token limit mid-file."

    ext = Path(path).suffix.lower()
    if ext == ".py":
        try:
            ast.parse(content, filename=path)
        except SyntaxError as exc:
            return False, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"

    elif ext in (".html", ".htm"):
        if "<html" in content.lower() and "</html>" not in content.lower():
            return False, "HTML file appears incomplete (missing closing '</html>')."

    elif ext == ".json":
        try:
            json.loads(content)
        except Exception as exc:
            return False, f"Invalid JSON syntax: {exc}"

    return False, None


@server.tool("grep")
async def grep(pattern: str, path: str = ".", max_results: int = 40) -> str:
    """Searches for a text or regex pattern across workspace files without reading whole files into context."""
    if not pattern or not pattern.strip():
        raise ToolError("INVALID_PATTERN: 'pattern' cannot be empty")

    root_path, runtime_home_path = _get_roots()
    target_rel = path.strip() if path and path.strip() else "."
    limit = max(1, min(100, int(max_results)))

    try:
        safe_target = safe_resolve_path_within_workspace(target_rel, root_path, must_exist=True)
    except PathJailViolation:
        raise ToolError("SECURITY_DENIED: Path escapes workspace directory")
    except FileNotFoundError:
        raise ToolError(f"NOT_FOUND: Path '{target_rel}' does not exist")

    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error:
        regex = re.compile(re.escape(pattern), re.IGNORECASE)

    ignored_dirs = {".git", ".agent_memory", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
    candidates = [safe_target] if safe_target.is_file() else sorted(safe_target.rglob("*"))
    matches: list[dict[str, Any]] = []
    truncated = False

    for item in candidates:
        if not item.is_file():
            continue
        if any(part in ignored_dirs for part in item.parts):
            continue
        if _is_reparse_point_or_symlink(item):
            continue
        denied, _ = is_path_in_denylist(item, runtime_home=runtime_home_path)
        if denied:
            continue
        try:
            if item.stat().st_size > MAX_FILE_READ_BYTES:
                continue
            rel_item = item.relative_to(root_path).as_posix()
            text = safe_open_read(rel_item, root_path, max_bytes=MAX_FILE_READ_BYTES, runtime_home=runtime_home_path)
        except Exception:
            continue

        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append({
                    "file": rel_item,
                    "line": line_no,
                    "text": line[:240],
                })
                if len(matches) >= limit:
                    truncated = True
                    break
        if truncated:
            break

    return json.dumps({"pattern": pattern, "matches": matches, "truncated": truncated}, ensure_ascii=False)


def _extract_docx_text(file_path: Path) -> str:
    with zipfile.ZipFile(file_path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n\n".join(paragraphs)


def _extract_xlsx_text(file_path: Path) -> str:
    with zipfile.ZipFile(file_path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            s_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in s_root.iter():
                if si.tag.endswith("}si"):
                    shared.append("".join(t.text for t in si.iter() if t.tag.endswith("}t") and t.text))
        lines: list[str] = []
        for name in sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
            lines.append(f"--- {Path(name).stem} ---")
            w_root = ET.fromstring(zf.read(name))
            for row in w_root.iter():
                if row.tag.endswith("}row"):
                    vals: list[str] = []
                    for c in row:
                        if not c.tag.endswith("}c"):
                            continue
                        c_type = c.attrib.get("t", "")
                        v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                        raw_v = v_el.text if (v_el is not None and v_el.text) else ""
                        if c_type == "s" and raw_v.isdigit() and int(raw_v) < len(shared):
                            vals.append(shared[int(raw_v)])
                        elif raw_v:
                            vals.append(raw_v)
                    if vals:
                        lines.append("\t".join(vals))
        return "\n".join(lines)


def _extract_pdf_text(file_path: Path, max_chars: int = 60_000) -> str:
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(file_path))
            pages = []
            total = 0
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    chunk = f"--- [Page {idx}] ---\n{txt}"
                    pages.append(chunk)
                    total += len(chunk)
                    if total >= max_chars:
                        break
            if pages:
                return "\n\n".join(pages)[:max_chars]
        except Exception:
            pass

    raw = file_path.read_bytes()
    chunks: list[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        stream_data = m.group(1)
        try:
            decompressed = zlib.decompress(stream_data)
        except Exception:
            decompressed = stream_data
        text_part = decompressed.decode("latin1", errors="ignore")
        if "BT" in text_part and "ET" in text_part:
            for str_m in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj|\[(.*?)\]\s*TJ", text_part, re.DOTALL):
                s1, s2 = str_m.group(1), str_m.group(2)
                if s1:
                    chunks.append(s1.replace("\\n", "\n").replace("\\(", "(").replace("\\)", ")"))
                elif s2:
                    inner = "".join(re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", s2))
                    if inner:
                        chunks.append(inner)
    result = " ".join(chunks)
    return result[:max_chars] if result.strip() else "[PDF contains scanned images or custom font encoding; use a Python script with pypdf/pdfplumber via fs__run_check]"


@server.tool("read")
async def read(path: str) -> str:
    """Reads the text content of a file located within the workspace (supports code/text as well as .pdf, .docx, and .xlsx documents!)."""
    root_path, runtime_home_path = _get_roots()

    try:
        safe_path = safe_resolve_path_within_workspace(path, root_path, must_exist=True)
    except PathJailViolation:
        raise ToolError("SECURITY_DENIED: Path escapes workspace directory")
    except FileNotFoundError:
        raise ToolError(f"FILE_NOT_FOUND: File '{path}' does not exist")

    try:
        check_secret_denylist(safe_path, runtime_home=runtime_home_path)
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Access to sensitive file is forbidden by denylist policy")

    if safe_path.is_dir():
        raise ToolError(f"IS_A_DIRECTORY: '{path}' is a directory; use list_dir instead")

    ext = safe_path.suffix.lower()
    if ext in (".pdf", ".docx", ".xlsx"):
        max_doc_bytes = 15 * 1024 * 1024
        file_size = safe_path.stat().st_size
        if file_size > max_doc_bytes:
            raise ToolError(f"FILE_TOO_LARGE: Document size ({file_size}B) exceeds 15MB limit")
        try:
            if ext == ".docx":
                return _extract_docx_text(safe_path)[:60_000]
            if ext == ".xlsx":
                return _extract_xlsx_text(safe_path)[:60_000]
            return _extract_pdf_text(safe_path, max_chars=60_000)
        except Exception as exc:
            raise ToolError(f"DOCUMENT_PARSE_ERROR: Failed extracting text from '{path}': {exc}")

    file_size = safe_path.stat().st_size
    if file_size > MAX_FILE_READ_BYTES:
        raise ToolError(
            f"FILE_TOO_LARGE: File size ({file_size}B) exceeds limit ({MAX_FILE_READ_BYTES}B). "
            "Use 'fs__read_outline' and 'fs__read_range' to inspect large files!"
        )

    try:
        return safe_open_read(path, root_path, max_bytes=MAX_FILE_READ_BYTES, runtime_home=runtime_home_path)
    except PathJailViolation:
        raise ToolError("SECURITY_DENIED: Open file handle points outside workspace (TOCTOU violation)")
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Access to sensitive file is forbidden by denylist policy")
    except Exception as e:
        raise ToolError(f"READ_ERROR: {e}")


@server.tool("list_dir")
async def list_dir(path: str = ".") -> str:
    """Lists files and subdirectories inside a relative workspace directory."""
    root_path, runtime_home_path = _get_roots()
    target_rel = path.strip() if path and path.strip() else "."

    try:
        safe_dir = safe_resolve_path_within_workspace(target_rel, root_path, must_exist=True)
    except PathJailViolation:
        raise ToolError("SECURITY_DENIED: Path escapes workspace directory")
    except FileNotFoundError:
        raise ToolError(f"DIR_NOT_FOUND: Directory '{target_rel}' does not exist")

    if is_git_internal_path(safe_dir, root_path):
        raise ToolError("SECURITY_DENIED: Listing '.git' internal directory is forbidden")

    if not safe_dir.is_dir():
        raise ToolError(f"NOT_A_DIRECTORY: '{target_rel}' is not a directory")

    entries: list[dict[str, Any]] = []
    try:
        for item in sorted(safe_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name.lower() == ".git":
                continue
            if _is_reparse_point_or_symlink(item):
                continue
            denied, _ = is_path_in_denylist(item, runtime_home=runtime_home_path)
            if denied:
                continue

            is_dir = item.is_dir()
            rel_item = item.relative_to(root_path).as_posix()
            entry_info: dict[str, Any] = {
                "name": item.name,
                "path": rel_item,
                "type": "dir" if is_dir else "file",
            }
            if not is_dir:
                try:
                    entry_info["size_bytes"] = item.stat().st_size
                except OSError:
                    entry_info["size_bytes"] = 0

            entries.append(entry_info)
            if len(entries) >= MAX_LIST_DIR_ENTRIES:
                break
    except Exception as exc:
        raise ToolError(f"LIST_DIR_ERROR: {exc}")

    return json.dumps({"directory": target_rel, "entries": entries}, ensure_ascii=False)


@server.tool("write_file")
async def write_file(path: str, content: str) -> str:
    """Creates or overwrites a text file within the workspace using handle verification."""
    root_path, runtime_home_path = _get_roots()

    is_token_truncated, syntax_warning = _check_file_completeness(path, content)
    clean_content = content.replace("# __TRUNCATED_BY_TOKEN_LIMIT__\n", "").replace("# __TRUNCATED_BY_TOKEN_LIMIT__", "")

    try:
        written_bytes = safe_open_write(
            path,
            clean_content,
            root_path,
            max_bytes=MAX_FILE_WRITE_BYTES,
            runtime_home=runtime_home_path,
        )
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Writing to sensitive file is forbidden by denylist policy")
    except IsADirectoryError:
        raise ToolError(f"IS_A_DIRECTORY: Cannot overwrite directory '{path}' as a file")
    except ValueError as exc:
        raise ToolError(f"FILE_TOO_LARGE: {exc}")
    except Exception as exc:
        raise ToolError(f"WRITE_ERROR: {exc}")

    if is_token_truncated:
        tail_lines = "\n".join(clean_content.splitlines()[-5:])
        return json.dumps(
            {
                "status": "incomplete_file_truncated",
                "path": path,
                "bytes_written": written_bytes,
                "warning": (
                    f"{syntax_warning} The file currently ends with:\n{tail_lines}\n"
                    f"Use 'fs__patch' on '{path}' with old_text='__APPEND__' to append the remaining lines."
                ),
            },
            ensure_ascii=False,
        )

    res: dict[str, Any] = {"status": "ok", "path": path, "bytes_written": written_bytes}
    if syntax_warning:
        res["syntax_warning"] = syntax_warning
    return json.dumps(res, ensure_ascii=False)


@server.tool("read_outline")
async def read_outline(path: str) -> str:
    """Returns a compact structural outline of a file (imports, classes, functions, and exact line numbers) without reading full function bodies. Use this to save tokens before calling read_range or patch!"""
    root_path, runtime_home_path = _get_roots()
    try:
        text = safe_open_read(path, root_path, max_bytes=MAX_FILE_READ_BYTES, runtime_home=runtime_home_path)
    except Exception as exc:
        raise ToolError(f"READ_OUTLINE_ERROR: {exc}")

    lines = text.splitlines()
    ext = Path(path).suffix.lower()
    outline: list[str] = [f"File: {path} ({len(lines)} lines, {len(text)} chars)"]

    if ext == ".py":
        try:
            tree = ast.parse(text, filename=path)
            for node in tree.body:
                end_ln = getattr(node, "end_lineno", node.lineno)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    outline.append(f"L{node.lineno}: {lines[node.lineno - 1].strip()}")
                elif isinstance(node, ast.ClassDef):
                    outline.append(f"L{node.lineno}-L{end_ln}: class {node.name}")
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            s_end = getattr(sub, "end_lineno", sub.lineno)
                            args = ", ".join(a.arg for a in sub.args.args)
                            outline.append(f"  L{sub.lineno}-L{s_end}: def {sub.name}({args})")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = ", ".join(a.arg for a in node.args.args)
                    outline.append(f"L{node.lineno}-L{end_ln}: def {node.name}({args})")
            return "\n".join(outline)
        except SyntaxError as exc:
            outline.append(f"WARNING: SyntaxError at line {exc.lineno}: {exc.msg}")

    sig_re = re.compile(
        r"^\s*(?:export\s+|async\s+|function\s+|const\s+[A-Za-z0-9_]+\s*=\s*(?:async\s*)?\(|class\s+|CREATE\s+TABLE|#[#]*\s+)"
    )
    for idx, ln in enumerate(lines, start=1):
        if sig_re.search(ln):
            outline.append(f"L{idx}: {ln.strip()[:120]}")
    return "\n".join(outline[:120])


@server.tool("run_check")
async def run_check(
    command: str,
    args: list[str] | None = None,
    cwd: str = ".",
    timeout_seconds: int = 120,
) -> str:
    """Executes a project scaffolding, dependency, migration, or verification command (uv, python, pytest, alembic, node, npm, npx, tsc, docker, docker-compose) inside the isolated workspace sandbox."""
    root_path, _ = _get_roots()
    raw_cmd = command.strip()
    arg_list = [str(a) for a in (args or [])]
    if " " in raw_cmd:
        import shlex
        try:
            parts = shlex.split(raw_cmd)
        except ValueError:
            parts = raw_cmd.split()
        if parts:
            raw_cmd = parts[0]
            arg_list = parts[1:] + arg_list
    cmd_clean = raw_cmd.lower()
    rel_cwd = cwd.strip() if cwd and cwd.strip() else "."

    try:
        safe_cwd = safe_resolve_path_within_workspace(rel_cwd, root_path, must_exist=False)
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")

    if _is_reparse_point_or_symlink(safe_cwd):
        raise ToolError("SECURITY_DENIED: Target working directory is a symlink or junction")
    if not safe_cwd.exists():
        safe_cwd.mkdir(parents=True, exist_ok=True)
    elif not safe_cwd.is_dir():
        raise ToolError(f"NOT_A_DIRECTORY: cwd '{rel_cwd}' is not a directory")

    for a in arg_list:
        for bad in (";", "&&", "||", "|", "`", ">", "<", "\n", "\r"):
            if bad in a:
                raise ToolError(f"SECURITY_DENIED: Forbidden shell metacharacter '{bad}' in arguments")

    if cmd_clean in ("python", "python3", "pytest", "alembic"):
        proj_py_candidates = [
            safe_cwd / ".venv" / "Scripts" / "python.exe",
            root_path / ".venv" / "Scripts" / "python.exe",
        ]
        proj_py = next((p.resolve() for p in proj_py_candidates if p.is_file()), None)
        exec_path = proj_py if proj_py is not None else Path(sys.executable).resolve()
        if cmd_clean == "pytest":
            full_argv = [str(exec_path), "-m", "pytest", *arg_list]
        elif cmd_clean == "alembic":
            full_argv = [str(exec_path), "-m", "alembic", *arg_list]
        else:
            full_argv = [str(exec_path), *arg_list]
    else:
        try:
            exec_path, _ = validate_guarded_command(
                [cmd_clean, *arg_list],
                workspace_dir=root_path,
                allowlist_executables=set(_ALLOWED_SANDBOX_BINARIES),
                allow_unsupervised=True,
            )
            full_argv = [str(exec_path), *arg_list]
        except Exception as exc:
            raise ToolError(f"SECURITY_DENIED: {exc}")

    isolated_env = {
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(safe_cwd),
        "MCP_WORKSPACE_ROOT": str(root_path),
    }
    for k in (
        "SystemRoot", "PATH", "TEMP", "TMP", "COMSPEC", "PATHEXT",
        "USERPROFILE", "LOCALAPPDATA", "APPDATA", "DOCKER_HOST",
        "PROGRAMFILES", "HOME", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
    ):
        if k in os.environ:
            isolated_env[k] = os.environ[k]

    eff_timeout = max(5, min(180, int(timeout_seconds)))
    job: WindowsJobObject | None = None
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    try:
        proc = subprocess.Popen(
            full_argv,
            cwd=str(safe_cwd),
            env=isolated_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        if sys.platform == "win32":
            try:
                job = WindowsJobObject()
                job.assign_process(proc.pid)
            except Exception:
                pass

        try:
            out_str, err_str = proc.communicate(timeout=eff_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            return json.dumps(
                {
                    "status": "timeout",
                    "exit_code": -1,
                    "error": f"Command timed out after {eff_timeout}s and was terminated by Job Object.",
                },
                ensure_ascii=False,
            )

        safe_out = str(redact_sensitive_text(out_str or ""))[-6000:]
        safe_err = str(redact_sensitive_text(err_str or ""))[-6000:]
        return json.dumps(
            {
                "status": "ok" if proc.returncode == 0 else "failed",
                "exit_code": proc.returncode,
                "cwd": rel_cwd,
                "stdout": safe_out,
                "stderr": safe_err,
            },
            ensure_ascii=False,
        )
    finally:
        if job is not None:
            job.close()


@server.tool("read_range")
async def read_range(path: str, start_line: int = 1, end_line: int = 100) -> str:
    """Reads a specific range of lines from a file with line numbers (e.g. L1..L100) to save context tokens."""
    root_path, runtime_home_path = _get_roots()
    try:
        text = safe_open_read(path, root_path, max_bytes=MAX_FILE_READ_BYTES, runtime_home=runtime_home_path)
    except Exception as exc:
        raise ToolError(f"READ_RANGE_ERROR: {exc}")

    all_lines = text.splitlines()
    total = len(all_lines)
    s_idx = max(1, int(start_line))
    e_idx = min(total, max(s_idx, min(int(end_line), s_idx + 250)))
    sliced = [f"{ln_no:4d} | {all_lines[ln_no - 1]}" for ln_no in range(s_idx, e_idx + 1)]
    header = f"[{path}: lines {s_idx}..{e_idx} of {total}]\n"
    return header + "\n".join(sliced)


@server.tool("patch")
async def patch(path: str, old_text: str, new_text: str) -> str:
    """Replaces an exact unique text block in an existing workspace file, or appends to the end if old_text='__APPEND__'."""
    if not old_text:
        raise ToolError("INVALID_PATCH: 'old_text' cannot be empty")

    root_path, runtime_home_path = _get_roots()

    try:
        current_content = safe_open_read(
            path,
            root_path,
            max_bytes=MAX_FILE_READ_BYTES,
            runtime_home=runtime_home_path,
        )
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Access to sensitive file is forbidden by denylist policy")
    except FileNotFoundError:
        raise ToolError(f"FILE_NOT_FOUND: File '{path}' does not exist")
    except Exception as exc:
        raise ToolError(f"READ_ERROR: {exc}")

    norm_old = old_text.replace("\r\n", "\n")
    norm_new = new_text.replace("\r\n", "\n")

    if norm_old.strip() == "__APPEND__":
        sep = "" if current_content.endswith("\n") else "\n"
        updated_content = current_content + sep + norm_new
    else:
        occurrences = current_content.count(norm_old)
        if occurrences == 1:
            updated_content = current_content.replace(norm_old, norm_new, 1)
        elif occurrences > 1:
            raise ToolError(
                f"PATCH_AMBIGUOUS: 'old_text' occurs {occurrences} times in '{path}'; provide more surrounding context"
            )
        else:
            cur_lines = current_content.splitlines(keepends=True)
            old_lines = [ln.strip() for ln in norm_old.splitlines()]
            while old_lines and not old_lines[-1]:
                old_lines.pop()
            if not old_lines:
                raise ToolError(f"PATCH_TARGET_NOT_FOUND: 'old_text' was not found in '{path}'")

            matched_starts: list[int] = []
            span = len(old_lines)
            for idx in range(0, len(cur_lines) - span + 1):
                if all(cur_lines[idx + j].strip() == old_lines[j] for j in range(span)):
                    matched_starts.append(idx)

            if len(matched_starts) == 0:
                raise ToolError(f"PATCH_TARGET_NOT_FOUND: 'old_text' was not found in '{path}'")
            if len(matched_starts) > 1:
                raise ToolError(
                    f"PATCH_AMBIGUOUS: 'old_text' matched {len(matched_starts)} blocks in '{path}'; provide more surrounding lines"
                )
            start_i = matched_starts[0]
            new_block = norm_new if norm_new.endswith("\n") else (norm_new + "\n")
            updated_content = "".join(cur_lines[:start_i]) + new_block + "".join(cur_lines[start_i + span :])

    is_token_truncated, syntax_warning = _check_file_completeness(path, updated_content)
    clean_updated = updated_content.replace("# __TRUNCATED_BY_TOKEN_LIMIT__\n", "").replace("# __TRUNCATED_BY_TOKEN_LIMIT__", "")

    try:
        written_bytes = safe_open_write(
            path,
            clean_updated,
            root_path,
            max_bytes=MAX_FILE_WRITE_BYTES,
            runtime_home=runtime_home_path,
        )
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Writing to sensitive file is forbidden by denylist policy")
    except ValueError as exc:
        raise ToolError(f"FILE_TOO_LARGE: {exc}")
    except Exception as exc:
        raise ToolError(f"WRITE_ERROR: {exc}")

    res: dict[str, Any] = {"status": "patched", "path": path, "bytes_written": written_bytes}
    if is_token_truncated:
        res["status"] = "incomplete_file_truncated"
        res["warning"] = f"{syntax_warning} Call 'fs__patch' with old_text='__APPEND__' to finish the file."
    elif syntax_warning:
        res["syntax_warning"] = syntax_warning
    return json.dumps(res, ensure_ascii=False)


@server.tool("edit_lines")
async def edit_lines(path: str, start_line: int, end_line: int, new_text: str) -> str:
    """Replaces an inclusive 1-based line range [start_line..end_line] in an existing workspace file."""
    root_path, runtime_home_path = _get_roots()
    try:
        current_content = safe_open_read(
            path,
            root_path,
            max_bytes=MAX_FILE_READ_BYTES,
            runtime_home=runtime_home_path,
        )
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Access to sensitive file is forbidden by denylist policy")
    except FileNotFoundError:
        raise ToolError(f"FILE_NOT_FOUND: File '{path}' does not exist")
    except Exception as exc:
        raise ToolError(f"READ_ERROR: {exc}")

    lines = current_content.splitlines(keepends=True)
    total = len(lines)
    s_i = int(start_line)
    e_i = int(end_line)
    if s_i < 1 or e_i < s_i or s_i > max(1, total + 1):
        raise ToolError(f"INVALID_LINE_RANGE: start_line={s_i}, end_line={e_i} out of range for file with {total} lines")

    norm_new = new_text.replace("\r\n", "\n")
    if norm_new and not norm_new.endswith("\n"):
        norm_new += "\n"

    updated_content = "".join(lines[: s_i - 1]) + norm_new + "".join(lines[min(e_i, total) :])
    _, syntax_warning = _check_file_completeness(path, updated_content)

    try:
        written_bytes = safe_open_write(
            path,
            updated_content,
            root_path,
            max_bytes=MAX_FILE_WRITE_BYTES,
            runtime_home=runtime_home_path,
        )
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Writing to sensitive file is forbidden by denylist policy")
    except ValueError as exc:
        raise ToolError(f"FILE_TOO_LARGE: {exc}")
    except Exception as exc:
        raise ToolError(f"WRITE_ERROR: {exc}")

    res: dict[str, Any] = {
        "status": "edited",
        "path": path,
        "replaced_lines": [s_i, min(e_i, total)],
        "bytes_written": written_bytes,
    }
    if syntax_warning:
        res["syntax_warning"] = syntax_warning
    return json.dumps(res, ensure_ascii=False)


@server.tool("delete_file")
async def delete_file(path: str) -> str:
    """Deletes a file within the workspace directory."""
    root_path, runtime_home_path = _get_roots()
    try:
        safe_target = safe_resolve_path_within_workspace(path, root_path, must_exist=True)
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except FileNotFoundError:
        raise ToolError(f"FILE_NOT_FOUND: File '{path}' does not exist")

    if is_git_internal_path(safe_target, root_path):
        raise ToolError("SECURITY_DENIED: Deleting '.git' internal files is forbidden")
    if _is_reparse_point_or_symlink(safe_target):
        raise ToolError("SECURITY_DENIED: Deleting symlinks/junctions is forbidden")
    try:
        check_secret_denylist(safe_target, runtime_home=runtime_home_path)
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Deleting sensitive file is forbidden by denylist policy")
    if safe_target.is_dir():
        raise ToolError(f"IS_A_DIRECTORY: '{path}' is a directory; delete_file only removes files")

    safe_target.unlink()
    return json.dumps({"status": "deleted", "path": path}, ensure_ascii=False)


@server.tool("move_file")
async def move_file(src_path: str, dst_path: str) -> str:
    """Moves or renames a file within the workspace directory."""
    root_path, runtime_home_path = _get_roots()
    try:
        safe_src = safe_resolve_path_within_workspace(src_path, root_path, must_exist=True)
        safe_dst = safe_resolve_path_within_workspace(dst_path, root_path, must_exist=False)
    except PathJailViolation as exc:
        raise ToolError(f"SECURITY_DENIED: {exc}")
    except FileNotFoundError:
        raise ToolError(f"FILE_NOT_FOUND: Source file '{src_path}' does not exist")

    if is_git_internal_path(safe_src, root_path) or is_git_internal_path(safe_dst, root_path):
        raise ToolError("SECURITY_DENIED: Moving '.git' internal files is forbidden")
    if _is_reparse_point_or_symlink(safe_src):
        raise ToolError("SECURITY_DENIED: Moving symlinks/junctions is forbidden")
    try:
        check_secret_denylist(safe_src, runtime_home=runtime_home_path)
        check_secret_denylist(safe_dst, runtime_home=runtime_home_path)
    except DenylistViolation:
        raise ToolError("SECURITY_DENIED: Access to sensitive file is forbidden by denylist policy")
    if safe_src.is_dir():
        raise ToolError(f"IS_A_DIRECTORY: '{src_path}' is a directory; move_file only moves files")

    safe_dst.parent.mkdir(parents=True, exist_ok=True)
    safe_src.replace(safe_dst)
    return json.dumps({"status": "moved", "src_path": src_path, "dst_path": dst_path}, ensure_ascii=False)


@server.tool("repo_map")
async def repo_map(max_chars: int = 8000, max_files: int = 200) -> str:
    """Returns a compact symbol map of the workspace (Python, TS/JS, Rust, C/C++, Go, Assembly)."""
    from agent_runtime.context.repo_map import build_repo_map

    ws = Path(os.getcwd()).resolve()
    clamped_chars = max(1000, min(int(max_chars), 24000))
    clamped_files = max(10, min(int(max_files), 500))
    rendered = await asyncio.to_thread(
        build_repo_map,
        ws,
        max_chars=clamped_chars,
        max_files=clamped_files,
    )
    return json.dumps({"workspace": str(ws), "repo_map": rendered}, ensure_ascii=False)


def main() -> None:
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()