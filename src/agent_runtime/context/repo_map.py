from __future__ import annotations

import ast
import os
from pathlib import Path
import re

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        "target",
        ".next",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".agent_worktrees",
        ".backups",
    }
)

CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".rs",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cc",
        ".go",
        ".asm",
        ".s",
        ".S",
    }
)

_TS_SYMBOL_RE = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:(class|interface|type|enum|function)\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"|const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)",
    re.MULTILINE,
)

_RUST_SYMBOL_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(struct|enum|trait|fn|mod|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)

_C_SYMBOL_RE = re.compile(
    r"^(?:(?:static|inline|extern|unsigned|signed|const|struct|enum|union|typedef)\s+)*"
    r"(?:(struct|enum|union)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
    r"|[A-Za-z_][A-Za-z0-9_*\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:\{|;))",
    re.MULTILINE,
)

_GO_SYMBOL_RE = re.compile(
    r"^(?:type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)"
    r"|func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\()",
    re.MULTILINE,
)

_ASM_SYMBOL_RE = re.compile(
    r"^(?:global\s+([A-Za-z_.][A-Za-z0-9_.$]*)|([A-Za-z_][A-Za-z0-9_]*):)",
    re.MULTILINE,
)


def extract_file_symbols(path: Path, max_symbols: int = 16) -> list[str]:
    """Extract top-level symbol signatures from a single source file."""
    ext = path.suffix
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    symbols: list[str] = []

    if ext == ".py":
        try:
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [
                        n.name
                        for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not n.name.startswith("_")
                    ][:5]
                    suffix = f"({', '.join(methods)})" if methods else ""
                    symbols.append(f"class {node.name}{suffix}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not node.name.startswith("_"):
                        args = [a.arg for a in node.args.args[:4]]
                        symbols.append(f"def {node.name}({', '.join(args)})")
        except SyntaxError:
            pass
        return symbols[:max_symbols]

    if ext in (".ts", ".tsx", ".js", ".jsx"):
        for m in _TS_SYMBOL_RE.finditer(text):
            if m.group(1) and m.group(2):
                symbols.append(f"{m.group(1)} {m.group(2)}")
            elif m.group(3):
                symbols.append(f"fn {m.group(3)}")
        return symbols[:max_symbols]

    if ext == ".rs":
        for m in _RUST_SYMBOL_RE.finditer(text):
            symbols.append(f"{m.group(1)} {m.group(2)}")
        return symbols[:max_symbols]

    if ext in (".c", ".h", ".cpp", ".hpp", ".cc"):
        for m in _C_SYMBOL_RE.finditer(text):
            if m.group(1) and m.group(2):
                symbols.append(f"{m.group(1)} {m.group(2)}")
            elif m.group(3) and m.group(3) not in ("if", "for", "while", "switch", "return"):
                symbols.append(f"fn {m.group(3)}()")
        return symbols[:max_symbols]

    if ext == ".go":
        for m in _GO_SYMBOL_RE.finditer(text):
            if m.group(1):
                symbols.append(f"type {m.group(1)}")
            elif m.group(2):
                symbols.append(f"func {m.group(2)}")
        return symbols[:max_symbols]

    if ext in (".asm", ".s", ".S"):
        for m in _ASM_SYMBOL_RE.finditer(text):
            lbl = m.group(1) or m.group(2)
            if lbl and lbl not in symbols:
                symbols.append(lbl)
        return symbols[:max_symbols]

    return []


def build_repo_map(
    workspace_dir: Path,
    *,
    max_chars: int = 8000,
    max_files: int = 200,
) -> str:
    """Walk ``workspace_dir`` and render a compact file + symbol map."""
    root = workspace_dir.resolve()
    if not root.is_dir():
        return ""

    entries: list[str] = []
    file_count = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        )
        for fname in sorted(filenames):
            if file_count >= max_files:
                break
            fpath = Path(dirpath) / fname
            if fpath.suffix not in CODE_EXTENSIONS:
                continue
            rel = fpath.relative_to(root).as_posix()
            syms = extract_file_symbols(fpath)
            if syms:
                entries.append(f"{rel}: {', '.join(syms)}")
            else:
                entries.append(rel)
            file_count += 1
        if file_count >= max_files:
            break

    if not entries:
        return ""

    out_lines: list[str] = []
    used = 0
    for line in entries:
        if used + len(line) + 1 > max_chars:
            remaining = len(entries) - len(out_lines)
            out_lines.append(f"... (+{remaining} more files)")
            break
        out_lines.append(line)
        used += len(line) + 1

    return "\n".join(out_lines)
