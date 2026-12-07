import ast
import asyncio
from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any

from agent_runtime.contracts.nodes import ValidatorNode
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.engine.executors.verify_registry import run_universal_verification
from agent_runtime.security.path_jail import safe_resolve_path_within_workspace
from agent_runtime.validation.schema_resolver import SchemaResolver

_IMPORT_TO_PYPI_ALIASES: dict[str, tuple[str, ...]] = {
    "psycopg2": ("psycopg2_binary", "psycopg2"),
    "yaml": ("pyyaml",),
    "dotenv": ("python_dotenv",),
    "jose": ("python_jose",),
    "jwt": ("pyjwt",),
    "pil": ("pillow",),
    "bs4": ("beautifulsoup4",),
    "cv2": ("opencv_python",),
    "sklearn": ("scikit_learn",),
    "telegram": ("python_telegram_bot",),
    "multipart": ("python_multipart",),
    "dateutil": ("python_dateutil",),
    "starlette": ("starlette", "fastapi"),
    "pydantic_settings": ("pydantic_settings",),
    "asyncpg": ("asyncpg",),
    "redis": ("redis",),
    "celery": ("celery",),
    "httpx": ("httpx",),
    "passlib": ("passlib",),
}

_BACKEND_ROUTE_RE = re.compile(
    r"@(?:app|router|api_router)\.(?:get|post|put|patch|delete|websocket|route)\(\s*['\"](/?[^'\"]*)['\"]",
    flags=re.IGNORECASE,
)

_BACKEND_PREFIX_RE = re.compile(
    r"include_router\([^)]*prefix\s*=\s*['\"](/[^'\"]+)['\"]",
    flags=re.IGNORECASE,
)

_FRONTEND_API_CALL_RE = re.compile(
    r"""(?:fetch|axios\.(?:get|post|put|patch|delete)|apiClient\.(?:get|post|put|patch|delete))\(\s*[`'"](?:https?://[^/`'"]+)?(/[^`'"]+)[`'"]""",
    flags=re.IGNORECASE,
)

_API_ROUTER_PREFIX_RE = re.compile(
    r"APIRouter\([^)]*prefix\s*=\s*['\"](/[^'\"]+)['\"]",
    flags=re.IGNORECASE,
)

_JS_STUB_CALLBACK_RE = re.compile(
    r"\b(on[A-Z][a-zA-Z0-9_]*)\s*[:=]\s*\{?\s*\([^)]*\)\s*=>\s*\{\s*\}",
)

_FORBIDDEN_STUB_MARKERS: tuple[str, ...] = (
    "omitted for brevity",
    "implementation omitted",
)


def _is_empty_or_stub_body(stmts: list[ast.stmt]) -> bool:
    real_stmts = [
        s
        for s in stmts
        if not (
            isinstance(s, ast.Pass)
            or (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and (isinstance(s.value.value, str) or s.value.value is Ellipsis)
            )
        )
    ]
    if not real_stmts:
        return True
    if len(real_stmts) == 1 and isinstance(real_stmts[0], ast.Raise):
        exc_node = real_stmts[0].exc
        if (
            isinstance(exc_node, ast.Call)
            and isinstance(exc_node.func, ast.Name)
            and exc_node.func.id == "NotImplementedError"
        ):
            return True
        if isinstance(exc_node, ast.Name) and exc_node.id == "NotImplementedError":
            return True
    return False


def _is_pure_literal_expr(expr: ast.expr | None) -> bool:
    if expr is None:
        return True
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_pure_literal_expr(e) for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(
            (k is None or _is_pure_literal_expr(k)) and _is_pure_literal_expr(v)
            for k, v in zip(expr.keys, expr.values, strict=False)
        )
    return False


def _is_dummy_stub_return(stmts: list[ast.stmt]) -> bool:
    """Returns True if a function body consists solely of literal stub returns."""
    real_stmts = [
        s
        for s in stmts
        if not (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        )
    ]
    if len(real_stmts) == 1 and isinstance(real_stmts[0], ast.Return):
        return _is_pure_literal_expr(real_stmts[0].value)
    return False


def _normalize_pkg_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(".", "_")


def _normalize_route_pattern(route: str) -> str:
    clean = route.split("?")[0].rstrip("/") or "/"
    clean = re.sub(r"\$\{[^}]+\}", "{param}", clean)
    clean = re.sub(r"\{[^}]+\}", "{param}", clean)
    clean = re.sub(r"/\d+(?=/|$)", "/{param}", clean)
    return clean.lower()


def _looks_like_file_path(value: str) -> bool:
    s = value.strip()
    if not s or " " in s or len(s) > 200:
        return False
    return "/" in s or "\\" in s or "." in Path(s).name


def _extract_type_name(ann: ast.expr | None) -> str | None:
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    if isinstance(ann, ast.Subscript):
        if isinstance(ann.value, ast.Name) and ann.value.id in ("Optional", "Annotated"):
            if isinstance(ann.slice, ast.Tuple) and ann.slice.elts:
                return _extract_type_name(ann.slice.elts[0])
            return _extract_type_name(ann.slice)
        return _extract_type_name(ann.value)
    return None


def _audit_specific_files_ast(files_to_check: list[str], workspace_dir: Path) -> list[str]:
    errors: list[str] = []
    py_trees: dict[str, ast.Module] = {}
    module_exports: dict[str, set[str]] = {}
    class_own_methods: dict[str, set[str]] = {}
    class_bases_map: dict[str, list[str]] = {}

    for rel in files_to_check:
        p = workspace_dir / rel
        if not p.is_file():
            continue

        raw_text = p.read_text(encoding="utf-8", errors="replace")
        low_text = raw_text.lower()
        for bad_marker in _FORBIDDEN_STUB_MARKERS:
            if bad_marker in low_text:
                errors.append(
                    f"STUB COMMENT in '{rel}': contains placeholder comment '{bad_marker}'. "
                    "Replace comments describing logic with actual working code, DB queries, and calculations!"
                )

        if '\\"' in raw_text and p.suffix.lower() in (".py", ".ts", ".tsx"):
            if re.search(r"(?:^|\s|\(|\[|,)\s*\\\"", raw_text):
                errors.append(
                    f"SYNTAX CORRUPTION in '{rel}': contains escaped quotes '\\\"' in code syntax. Rewrite clean valid code."
                )

        suffix = p.suffix.lower()
        fname = p.name.lower()

        if suffix == ".py":
            norm_rel_low = "/" + rel.replace("\\", "/").lstrip("./").lower()
            is_router_dir = "/api/" in norm_rel_low or "/routers/" in norm_rel_low or "/endpoints/" in norm_rel_low
            is_domain_logic_file = any(
                seg in norm_rel_low
                for seg in ("/repositories/", "/services/", "/api/", "/routers/", "/endpoints/")
            ) and "/tests/" not in norm_rel_low

            if is_router_dir and fname not in ("__init__.py", "deps.py", "dependencies.py"):
                if "APIRouter" not in raw_text or not re.search(
                    r"@\w+\.(?:get|post|put|patch|delete|websocket|route)\b", raw_text
                ):
                    errors.append(
                        f"MISSING API ROUTER in '{rel}': file is in API routers folder but has no `APIRouter()` or `@router.<method>` endpoints!"
                    )

            try:
                tree = ast.parse(raw_text, filename=rel)
                py_trees[rel] = tree
                exports: set[str] = set()
                _benign_fn_names = {"health", "health_check", "ping", "readiness", "liveness", "get_settings"}

                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        exports.add(node.name)
                        if not node.name.startswith("_") and _is_empty_or_stub_body(node.body):
                            errors.append(
                                f"EMPTY FUNCTION STUB in '{rel}': function '{node.name}()' at line {node.lineno} has no implementation (only pass/...). Write complete business logic!"
                            )
                    elif isinstance(node, ast.ClassDef):
                        exports.add(node.name)
                        c_methods: set[str] = set()
                        base_names: list[str] = []
                        for b in node.bases:
                            b_name = _extract_type_name(b)
                            if b_name:
                                base_names.append(b_name)
                        is_abstract_base = any(b in ("ABC", "Protocol") for b in base_names)

                        for sub in node.body:
                            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                c_methods.add(sub.name)
                                if not sub.name.startswith("_"):
                                    is_abstractmethod = any(
                                        (isinstance(d, ast.Name) and "abstract" in d.id)
                                        or (isinstance(d, ast.Attribute) and "abstract" in d.attr)
                                        for d in sub.decorator_list
                                    )
                                    if not is_abstract_base and not is_abstractmethod and _is_empty_or_stub_body(sub.body):
                                        errors.append(
                                            f"EMPTY METHOD STUB in '{rel}': method '{node.name}.{sub.name}()' at line {sub.lineno} "
                                            "is an empty 'pass' stub! Implement real repository/service logic."
                                        )
                        class_own_methods[node.name] = c_methods
                        class_bases_map[node.name] = base_names
                    elif isinstance(node, ast.Assign):
                        for t in node.targets:
                            if isinstance(t, ast.Name):
                                exports.add(t.id)
                    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        exports.add(node.target.id)
                    elif isinstance(node, ast.ImportFrom):
                        for al in node.names:
                            exports.add(al.asname or al.name)
                module_exports[rel] = exports
            except SyntaxError as exc:
                errors.append(f"SyntaxError in '{rel}' at line {exc.lineno}: {exc.msg}")

        elif suffix == ".json":
            try:
                json.loads(raw_text)
            except Exception as exc:
                errors.append(f"Invalid JSON in '{rel}': {exc}")

        elif suffix in (".js", ".jsx", ".ts", ".tsx"):
            for m in _JS_STUB_CALLBACK_RE.finditer(raw_text):
                line_no = raw_text[: m.start()].count("\n") + 1
                errors.append(
                    f"STUB CALLBACK in '{rel}' at line {line_no}: '{m.group(1)}' is an empty '() => {{}}' stub. Implement real handler logic!"
                )

        elif suffix in (".html", ".htm"):
            if "<html" in low_text and "</html>" not in low_text:
                errors.append(f"TRUNCATED HTML in '{rel}': missing closing '</html>' tag.")

        elif suffix == ".sql":
            if not re.search(r"\b(CREATE|ALTER|INSERT|SELECT|UPDATE|DELETE|DROP|WITH)\b", raw_text, re.IGNORECASE):
                errors.append(f"Invalid SQL in '{rel}': no SQL statements found.")
            elif raw_text.count("(") != raw_text.count(")"):
                errors.append(f"SQL syntax warning in '{rel}': unbalanced parentheses '(' vs ')'.")

        elif fname == "dockerfile" or suffix == ".dockerfile":
            if not re.search(r"^\s*FROM\s+\S+", raw_text, re.IGNORECASE | re.MULTILINE):
                errors.append(f"Invalid Dockerfile '{rel}': missing 'FROM <image>' instruction.")
            if not re.search(r"^\s*(CMD|ENTRYPOINT)\s+", raw_text, re.IGNORECASE | re.MULTILINE):
                errors.append(f"Invalid Dockerfile '{rel}': missing 'CMD' or 'ENTRYPOINT' instruction.")

    local_top_packages = {
        Path(r).parts[0].lower() if len(Path(r).parts) > 1 else Path(r).stem.lower()
        for r in module_exports
    } | {"app", "backend"}

    for rel, tree in py_trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod_parts = node.module.split(".")
                top_pkg = mod_parts[0].lower()
                if node.level == 0 and top_pkg not in local_top_packages:
                    continue

                exact_mod_path = "/".join(mod_parts).lower() + ".py"
                prefixed_mod_path = "backend/" + exact_mod_path
                mod_suffix = "/" + "/".join(mod_parts[-2:]).lower() + ".py" if len(mod_parts) >= 2 else ""
                mod_stem = mod_parts[-1].lower()

                target_rel = next(
                    (
                        r
                        for r in module_exports
                        if r.lower() in (exact_mod_path, prefixed_mod_path) and r != rel
                    ),
                    None,
                )
                if target_rel is None and mod_suffix:
                    target_rel = next(
                        (r for r in module_exports if r.lower().endswith(mod_suffix) and r != rel),
                        None,
                    )
                if target_rel is None and (node.level > 0 or len(mod_parts) == 1):
                    same_dir = Path(rel).parent.as_posix().lower()
                    target_rel = next(
                        (
                            r
                            for r in module_exports
                            if Path(r).stem.lower() == mod_stem
                            and Path(r).parent.as_posix().lower() == same_dir
                            and r != rel
                        ),
                        None,
                    )

                if target_rel:
                    available = module_exports[target_rel]
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in available:
                            errors.append(
                                f"BROKEN IMPORT in '{rel}': imports '{alias.name}' from '{node.module}', "
                                f"but '{alias.name}' does not exist in '{target_rel}' (available: {sorted(available)})."
                            )

    resolved_class_methods: dict[str, set[str]] = {}
    _safe_builtin_bases = {"object", "Generic", "ABC", "Protocol"}

    def _resolve_methods(cls_name: str, visiting: set[str]) -> set[str] | None:
        if cls_name in resolved_class_methods:
            return resolved_class_methods[cls_name]
        if cls_name not in class_own_methods or cls_name in visiting:
            return None
        visiting.add(cls_name)
        methods = set(class_own_methods[cls_name])
        for base in class_bases_map.get(cls_name, ()):
            if base in _safe_builtin_bases:
                continue
            base_methods = _resolve_methods(base, visiting)
            if base_methods is None:
                return None
            methods |= base_methods
        resolved_class_methods[cls_name] = methods
        return methods

    for cname in class_own_methods:
        _resolve_methods(cname, set())

    def _collect_fn_types(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        self_attrs: dict[str, str],
    ) -> dict[str, str]:
        local_vars: dict[str, str] = {}
        for arg in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs):
            t_name = _extract_type_name(arg.annotation)
            if t_name in resolved_class_methods:
                local_vars[arg.arg] = t_name
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.AnnAssign):
                t_name = _extract_type_name(sub.annotation)
                if t_name in resolved_class_methods:
                    if isinstance(sub.target, ast.Name):
                        local_vars[sub.target.id] = t_name
                    elif (
                        isinstance(sub.target, ast.Attribute)
                        and isinstance(sub.target.value, ast.Name)
                        and sub.target.value.id == "self"
                    ):
                        self_attrs[sub.target.attr] = t_name
            elif isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                tgt = sub.targets[0]
                inferred: str | None = None
                if isinstance(sub.value, ast.Name) and sub.value.id in local_vars:
                    inferred = local_vars[sub.value.id]
                elif isinstance(sub.value, ast.Call):
                    c_name = _extract_type_name(sub.value.func)
                    if c_name in resolved_class_methods:
                        inferred = c_name
                if inferred:
                    if isinstance(tgt, ast.Name):
                        local_vars[tgt.id] = inferred
                    elif (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"
                    ):
                        self_attrs[tgt.attr] = inferred
        return local_vars

    def _check_calls_in_fn(
        rel_path: str,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        local_vars: dict[str, str],
        self_attrs: dict[str, str],
    ) -> None:
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                method_name = sub.func.attr
                if method_name.startswith("_"):
                    continue
                target_cls: str | None = None
                if isinstance(sub.func.value, ast.Name):
                    target_cls = local_vars.get(sub.func.value.id)
                elif (
                    isinstance(sub.func.value, ast.Attribute)
                    and isinstance(sub.func.value.value, ast.Name)
                    and sub.func.value.value.id == "self"
                ):
                    target_cls = self_attrs.get(sub.func.value.attr)

                if target_cls and target_cls in resolved_class_methods:
                    if method_name not in resolved_class_methods[target_cls]:
                        errors.append(
                            f"MISSING CLASS METHOD in '{rel_path}' at line {sub.lineno}: "
                            f"calls '{target_cls}.{method_name}()', but '{method_name}' is not defined on '{target_cls}' "
                            f"(add '{method_name}' to '{target_cls}' via fs__patch or fix the call; available: {sorted(m for m in resolved_class_methods[target_cls] if not m.startswith('_'))})."
                        )

    for rel, tree in py_trees.items():
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                lvars = _collect_fn_types(node, {})
                _check_calls_in_fn(rel, node, lvars, {})
            elif isinstance(node, ast.ClassDef):
                c_self_attrs: dict[str, str] = {}
                for sub in node.body:
                    if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                        t_name = _extract_type_name(sub.annotation)
                        if t_name in resolved_class_methods:
                            c_self_attrs[sub.target.id] = t_name
                fn_lvars: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict[str, str]]] = []
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fn_lvars.append((sub, _collect_fn_types(sub, c_self_attrs)))
                for sub, lvars in fn_lvars:
                    _check_calls_in_fn(rel, sub, lvars, c_self_attrs)

    return errors


def _check_typescript_consistency(workspace_dir: Path) -> list[str]:
    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".agent_memory", "dist", "build"}
    ts_files = [
        p for p in sorted(workspace_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in (".ts", ".tsx")
        and not any(part in ignored or part.startswith(".") for part in p.parts)
    ]
    if not ts_files:
        return []

    fe_root = workspace_dir / "frontend"
    src_root = fe_root / "src" if (fe_root / "src").is_dir() else (workspace_dir / "src" if (workspace_dir / "src").is_dir() else workspace_dir)

    exports_by_rel: dict[str, set[str]] = {}
    has_default_by_rel: set[str] = set()
    file_texts: dict[str, str] = {}

    export_decl_re = re.compile(
        r"^\s*export\s+(?:declare\s+)?(?:async\s+)?(?:interface|type|enum|class|function|const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)",
        flags=re.MULTILINE,
    )
    export_list_re = re.compile(r"export\s*\{([^}]+)\}", flags=re.DOTALL)
    default_export_re = re.compile(r"^\s*export\s+default\b", flags=re.MULTILINE)

    for tf in ts_files:
        rel = tf.relative_to(workspace_dir).as_posix()
        txt = tf.read_text(encoding="utf-8", errors="replace")
        file_texts[rel] = txt
        exps: set[str] = set(export_decl_re.findall(txt))
        for raw_blk in export_list_re.findall(txt):
            for item in raw_blk.split(","):
                clean_it = item.strip()
                if not clean_it:
                    continue
                if " as " in clean_it:
                    exps.add(clean_it.split(" as ", 1)[1].strip())
                else:
                    exps.add(clean_it)
        if default_export_re.search(txt):
            has_default_by_rel.add(rel)
            exps.add("default")
        exports_by_rel[rel] = exps

    def _resolve_ts_target(from_file: Path, spec_str: str) -> str | None:
        if spec_str.startswith("@/"):
            base = src_root / spec_str[2:]
        elif spec_str.startswith("."):
            base = from_file.parent / spec_str
        else:
            return None

        cands = [
            base,
            base.with_suffix(".ts"),
            base.with_suffix(".tsx"),
            base / "index.ts",
            base / "index.tsx",
        ]
        ws_res = workspace_dir.resolve()
        for c in cands:
            try:
                rc = c.resolve()
                if rc.is_relative_to(ws_res) and rc.is_file():
                    return rc.relative_to(ws_res).as_posix()
            except Exception:
                pass
        return "__MISSING__"

    errors: list[str] = []
    import_stmt_re = re.compile(
        r"""^\s*import\s+(?:type\s+)?(.+?)\s+from\s+['"]([^'"]+)['"]""",
        flags=re.MULTILINE | re.DOTALL,
    )

    for tf in ts_files:
        rel = tf.relative_to(workspace_dir).as_posix()
        txt = file_texts[rel]
        for clause, spec_str in import_stmt_re.findall(txt):
            if not (spec_str.startswith(".") or spec_str.startswith("@/")):
                continue
            target_rel = _resolve_ts_target(tf, spec_str)
            if target_rel == "__MISSING__":
                errors.append(
                    f"MISSING TS MODULE in '{rel}': imports '{spec_str}', which does not exist on disk."
                )
                continue
            if target_rel is None or target_rel not in exports_by_rel:
                continue

            if "export *" in file_texts.get(target_rel, ""):
                continue

            target_exports = exports_by_rel[target_rel]
            brace_m = re.search(r"\{([^}]+)\}", clause)
            if brace_m:
                for raw_sym in brace_m.group(1).split(","):
                    sym_clean = re.sub(r"^\s*type\s+", "", raw_sym.strip())
                    if not sym_clean:
                        continue
                    orig_sym = sym_clean.split(" as ", 1)[0].strip() if " as " in sym_clean else sym_clean
                    if orig_sym and orig_sym not in target_exports:
                        errors.append(
                            f"BROKEN TS TYPE/IMPORT in '{rel}': imports '{orig_sym}' from '{target_rel}', "
                            f"but '{orig_sym}' is NOT exported in '{target_rel}' (exported: {sorted(target_exports)[:16]})."
                        )

            before_brace = clause.split("{", 1)[0].strip().rstrip(",").strip()
            if before_brace and not before_brace.startswith("*"):
                if target_rel not in has_default_by_rel:
                    errors.append(
                        f"BROKEN TS DEFAULT IMPORT in '{rel}': default-imports '{before_brace}' from '{target_rel}', "
                        f"but '{target_rel}' has no `export default`."
                    )

        if len(errors) >= 8:
            break

    if fe_root.is_dir() and (fe_root / "tsconfig.json").is_file() and (fe_root / "node_modules").is_dir():
        npx_bin = shutil.which("npx.cmd") or shutil.which("npx")
        if npx_bin:
            try:
                proc = subprocess.run(
                    [npx_bin, "tsc", "--noEmit", "--pretty", "false"],
                    cwd=str(fe_root),
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                if proc.returncode != 0:
                    tsc_lines = [
                        ln.strip()
                        for ln in f"{proc.stdout}\n{proc.stderr}".splitlines()
                        if "error TS" in ln
                    ]
                    for t_err in tsc_lines[:8]:
                        errors.append(f"TSC TYPE ERROR: {t_err[:280]}")
            except Exception:
                pass

    return errors[:10]


def _check_frontend_build(workspace_dir: Path) -> list[str]:
    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".agent_memory", "dist", "build"}
    package_files = [
        p for p in sorted(workspace_dir.rglob("package.json"))
        if not any(part in ignored or part.startswith(".") for part in p.relative_to(workspace_dir).parts)
    ]
    source_exts = {".js", ".jsx", ".ts", ".tsx"}
    errors: list[str] = []
    checked = 0

    if not package_files:
        has_frontend_sources = any(
            p.is_file()
            and p.suffix.lower() in source_exts
            and not any(part in ignored or part.startswith(".") for part in p.relative_to(workspace_dir).parts)
            for p in workspace_dir.rglob("*")
        )
        return ["MISSING FRONTEND MANIFEST: JavaScript/TypeScript files exist but no package.json was found."] if has_frontend_sources else []

    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    for package_file in package_files:
        try:
            package_data = json.loads(package_file.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue  # The general JSON validator reports malformed package manifests.
        scripts = package_data.get("scripts", {}) if isinstance(package_data, Mapping) else {}
        if not isinstance(scripts, Mapping) or not scripts.get("build"):
            continue
        if not npm_bin:
            errors.append("FRONTEND BUILD UNAVAILABLE: npm is not installed or is not on PATH.")
            break
        checked += 1
        try:
            proc = subprocess.run(
                [npm_bin, "run", "build"],
                cwd=str(package_file.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            tail = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            errors.append(f"FRONTEND BUILD TIMEOUT in '{package_file.parent.relative_to(workspace_dir).as_posix() or '.'}' after 120s.\n{tail[-1000:]}")
            break
        except Exception as exc:
            errors.append(f"FRONTEND BUILD ERROR in '{package_file.parent}': {exc}")
            break
        if proc.returncode != 0:
            output = f"{proc.stdout}\n{proc.stderr}".strip()[-1400:]
            rel_root = package_file.parent.relative_to(workspace_dir).as_posix() or "."
            errors.append(f"FRONTEND BUILD FAILED in '{rel_root}' (exit {proc.returncode}).\n{output}")
            break

    if checked == 0 and not errors:
        return []
    return errors[:5]


def _check_docker_files(workspace_dir: Path) -> list[str]:
    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".agent_memory"}
    errors: list[str] = []

    compose_files = [
        p for p in workspace_dir.rglob("docker-compose*.y*ml")
        if p.is_file() and not any(part in ignored or part.startswith(".") for part in p.parts)
    ]
    dockerfiles = [
        p for p in workspace_dir.rglob("*")
        if p.is_file()
        and (p.name.lower() == "dockerfile" or p.suffix.lower() == ".dockerfile")
        and not any(part in ignored or part.startswith(".") for part in p.parts)
    ]

    service_contexts: list[Path] = []
    for cf in compose_files:
        rel_cf = cf.relative_to(workspace_dir).as_posix()
        txt = cf.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"^\s*context\s*:\s*([^\s#]+)", txt, flags=re.MULTILINE):
            ctx_val = m.group(1).strip("'\"")
            ctx_p = (cf.parent / ctx_val).resolve()
            if not ctx_p.is_dir():
                errors.append(f"DOCKER COMPOSE ERROR in '{rel_cf}': build context '{ctx_val}' directory does not exist.")
            else:
                service_contexts.append(ctx_p)
        for m in re.finditer(r"^\s*build\s*:\s*(\./[^\s#]+|[a-zA-Z0-9_.-]+)\s*$", txt, flags=re.MULTILINE):
            ctx_val = m.group(1).strip("'\"")
            ctx_p = (cf.parent / ctx_val).resolve()
            if not ctx_p.is_dir():
                errors.append(f"DOCKER COMPOSE ERROR in '{rel_cf}': build directory '{ctx_val}' does not exist.")
            else:
                service_contexts.append(ctx_p)
        for m in re.finditer(r"^\s*dockerfile\s*:\s*([^\s#]+)", txt, flags=re.MULTILINE):
            df_val = m.group(1).strip("'\"")
            if not (cf.parent / df_val).is_file() and not any((c / df_val).is_file() for c in service_contexts):
                errors.append(f"DOCKER COMPOSE ERROR in '{rel_cf}': dockerfile '{df_val}' not found.")

    for df in dockerfiles:
        rel_df = df.relative_to(workspace_dir).as_posix()
        txt = df.read_text(encoding="utf-8", errors="replace")
        ctx_dir = df.parent
        has_pyproject = (ctx_dir / "pyproject.toml").is_file() or (workspace_dir / "pyproject.toml").is_file()
        has_reqs = (ctx_dir / "requirements.txt").is_file() or (workspace_dir / "requirements.txt").is_file()

        for line_no, raw_ln in enumerate(txt.splitlines(), start=1):
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            if re.match(r"^COPY\s+", ln, re.IGNORECASE):
                if "--from=" in ln.lower():
                    continue
                parts = [tok for tok in ln.split()[1:] if not tok.startswith("--")]
                if len(parts) >= 2:
                    srcs = parts[:-1]
                    for src in srcs:
                        clean_src = src.strip("'\"").rstrip("*")
                        if not clean_src or clean_src in (".", "./"):
                            continue
                        if clean_src.endswith("requirements.txt") and not has_reqs and has_pyproject:
                            errors.append(
                                f"DOCKERFILE BUILD ERROR in '{rel_df}' line {line_no}: 'COPY {src}' will FAIL because this project uses 'uv' ('pyproject.toml'), not 'requirements.txt'! "
                                "Copy 'pyproject.toml' (and 'uv.lock*') and run 'uv sync --no-dev' or 'pip install .'."
                            )
                            continue
                        cand1 = ctx_dir / clean_src.rstrip("/")
                        cand2 = workspace_dir / clean_src.rstrip("/")
                        if not cand1.exists() and not cand2.exists():
                            errors.append(
                                f"DOCKERFILE COPY ERROR in '{rel_df}' line {line_no}: source '{src}' does not exist in build context '{ctx_dir.relative_to(workspace_dir).as_posix()}'."
                            )

    docker_bin = shutil.which("docker.exe") or shutil.which("docker")
    if docker_bin and compose_files:
        try:
            proc = subprocess.run(
                [docker_bin, "compose", "-f", str(compose_files[0]), "config", "-q"],
                cwd=str(workspace_dir),
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode != 0 and proc.stderr.strip():
                err_txt = proc.stderr.strip()
                if "dockerDesktop" not in err_txt and "pipe" not in err_txt.lower():
                    errors.append(f"DOCKER COMPOSE CONFIG INVALID: {err_txt[:400]}")
        except Exception:
            pass

    return errors[:8]


def _check_frontend_backend_api_contracts(workspace_dir: Path, *, check_global_contract: bool = False) -> list[str]:
    contract_file = workspace_dir / "contract.json"
    contract_routes: set[str] = set()
    if check_global_contract and contract_file.is_file():
        try:
            c_data = json.loads(contract_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(c_data, Mapping):
                raw_eps = c_data.get("api_endpoints")
                if isinstance(raw_eps, Mapping):
                    for ep_key in raw_eps.keys():
                        parts = str(ep_key).strip().split()
                        raw_path = parts[-1] if parts else ""
                        if raw_path.startswith("/"):
                            contract_routes.add(_normalize_route_pattern(raw_path))
                elif isinstance(raw_eps, list):
                    for ep_item in raw_eps:
                        if isinstance(ep_item, Mapping) and isinstance(ep_item.get("path"), str):
                            raw_path = ep_item["path"].strip()
                            if raw_path.startswith("/"):
                                contract_routes.add(_normalize_route_pattern(raw_path))
        except Exception:
            pass

    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".agent_memory", "dist", "build"}
    py_files = [
        p
        for p in workspace_dir.rglob("*.py")
        if not any(part in ignored or part.startswith(".") for part in p.parts)
    ]
    fe_files = [
        p
        for p in workspace_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".js", ".jsx", ".ts", ".tsx", ".html")
        and not any(part in ignored or part.startswith(".") for part in p.parts)
    ]
    if not py_files:
        return []

    mismatches: list[str] = []

    py_texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in py_files}
    main_files = [p for p in py_files if p.name.lower() in ("main.py", "app.py")]
    init_router_files = [
        p for p in py_files
        if ("/api/" in f"/{p.relative_to(workspace_dir).as_posix().lower()}" or "/routers/" in f"/{p.relative_to(workspace_dir).as_posix().lower()}")
        and p.name.lower() in ("__init__.py", "router.py", "routes.py")
        and "include_router" in py_texts[p]
    ]
    endpoint_router_files = [
        p for p in py_files
        if ("/api/" in f"/{p.relative_to(workspace_dir).as_posix().lower()}" or "/routers/" in f"/{p.relative_to(workspace_dir).as_posix().lower()}")
        and p.name.lower() not in ("__init__.py", "deps.py", "dependencies.py")
        and "APIRouter" in py_texts[p]
        and _BACKEND_ROUTE_RE.search(py_texts[p])
    ]

    aggregator_text = "\n".join(py_texts[p] for p in [*main_files, *init_router_files])
    main_text = "\n".join(py_texts[p] for p in main_files)

    if main_files and endpoint_router_files:
        unmounted: list[str] = []
        for ep_file in endpoint_router_files:
            rel_ep = ep_file.relative_to(workspace_dir).as_posix()
            stem = ep_file.stem
            has_ref = bool(re.search(rf"\b{re.escape(stem)}\b", aggregator_text))
            if not has_ref or "include_router" not in aggregator_text:
                unmounted.append(rel_ep)
        if unmounted:
            mismatches.append(
                f"UNMOUNTED BACKEND ROUTERS: {unmounted} define FastAPI endpoints, but are NOT imported and mounted with 'include_router(...)' in 'main.py' / 'api/v1/__init__.py'! Patch 'main.py' (or 'api/v1/__init__.py') to include all routers."
            )

        if init_router_files and "include_router" not in main_text:
            mismatches.append(
                "UNMOUNTED API AGGREGATOR: 'api/v1/__init__.py' aggregates routers, but 'main.py' does NOT call 'app.include_router(...)'!"
            )

    main_prefixes = [p.rstrip("/") for p in _BACKEND_PREFIX_RE.findall(main_text)] or [""]
    agg_only_text = "\n".join(py_texts[p] for p in init_router_files)
    agg_prefixes = [p.rstrip("/") for p in _API_ROUTER_PREFIX_RE.findall(agg_only_text)] or [""]

    mounted_routes: set[str] = set()
    for pf in py_files:
        txt = py_texts[pf]
        local_router_prefixes = [p.rstrip("/") for p in _API_ROUTER_PREFIX_RE.findall(txt)] or [""]
        inc_match = re.findall(
            rf"include_router\(\s*{re.escape(pf.stem)}[^)]*prefix\s*=\s*['\"](/[^'\"]+)['\"]",
            aggregator_text,
            flags=re.IGNORECASE,
        )
        include_prefixes = [x.rstrip("/") for x in inc_match] or [""]

        is_in_main = pf in main_files
        routes_in_file = _BACKEND_ROUTE_RE.findall(txt)
        if not routes_in_file:
            continue

        for r_path in routes_in_file:
            clean_r = "/" + r_path.lstrip("/")
            if is_in_main:
                combined_list = [clean_r]
            else:
                combined_list = []
                for mp in main_prefixes:
                    for ap in agg_prefixes:
                        for ip in include_prefixes:
                            for lp in local_router_prefixes:
                                full = "".join(
                                    part for part in (mp, ap, ip, lp, "" if clean_r == "/" else clean_r) if part
                                ) or "/"
                                combined_list.append(full)

            for full_url in combined_list:
                norm_full = _normalize_route_pattern(full_url)
                if "/api/v1/api/v1" in norm_full or "/api/api" in norm_full:
                    rel_pf = pf.relative_to(workspace_dir).as_posix()
                    mismatches.append(
                        f"DUPLICATE API PREFIX in '{rel_pf}': resolved route '{full_url}' duplicates '/api/v1' across main.py / __init__.py / APIRouter(prefix=...)! Keep '/api/v1' in ONE place only."
                    )
                mounted_routes.add(norm_full)

    if not mounted_routes:
        return mismatches[:8]

    if check_global_contract and contract_routes and py_files:
        for req_route in sorted(contract_routes):
            if req_route.startswith("/api/") and req_route not in mounted_routes:
                mismatches.append(
                    f"CONTRACT ROUTE MISSING IN BACKEND: 'contract.json' requires endpoint '{req_route}', "
                    f"but no matching mounted route exists in FastAPI (mounted: {sorted(mounted_routes)[:12]})."
                )

    fe_base_prefix = ""
    for ff in fe_files:
        if ff.name.lower() in ("client.ts", "client.js", "api.ts", "api.js"):
            txt = ff.read_text(encoding="utf-8", errors="replace")
            m_base = re.search(r"baseURL\s*:\s*[^'\"`\n]*['\"`](/api(?:/v\d+)?)['\"`]", txt)
            if m_base:
                fe_base_prefix = m_base.group(1).rstrip("/")
                break

    seen_calls: set[str] = set()
    for ff in fe_files:
        txt = ff.read_text(encoding="utf-8", errors="replace")
        rel_fe = ff.relative_to(workspace_dir).as_posix()
        for raw_url in _FRONTEND_API_CALL_RE.findall(txt):
            clean_url = raw_url.split("?")[0]
            if fe_base_prefix and clean_url.startswith(fe_base_prefix):
                mismatches.append(
                    f"DUPLICATE FRONTEND API PREFIX in '{rel_fe}': client sets baseURL='{fe_base_prefix}' AND endpoint uses '{clean_url}' (becomes '{fe_base_prefix}{clean_url}')! Remove '{fe_base_prefix}' from endpoint path."
                )
                continue
            effective_url = f"{fe_base_prefix}{clean_url}" if (fe_base_prefix and not clean_url.startswith("/api/")) else clean_url
            if not effective_url.startswith("/api/"):
                continue
            norm_call = _normalize_route_pattern(effective_url)
            if norm_call in seen_calls:
                continue
            seen_calls.add(norm_call)
            if mounted_routes and norm_call not in mounted_routes:
                avail_sample = ", ".join(sorted(r for r in mounted_routes if r.startswith("/api/"))[:10])
                mismatches.append(
                    f"API CONTRACT MISMATCH: Frontend '{rel_fe}' calls '{effective_url}', "
                    f"but no matching mounted route exists in backend (mounted: {avail_sample})."
                )

    return mismatches[:8]


def _check_contract_and_status_backlog_completion(
    node_id: str,
    checked_files: list[str],
    workspace_dir: Path,
) -> list[str]:
    is_final_qa = "qa_validator" in node_id or "final_validator" in node_id
    if not is_final_qa:
        return []

    contract_path = workspace_dir / "contract.json"
    planned_files: list[str] = []

    if contract_path.is_file():
        try:
            c_data = json.loads(contract_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(c_data, Mapping) and isinstance(c_data.get("files"), list):
                for raw_f in c_data["files"]:
                    if isinstance(raw_f, str) and raw_f.strip():
                        clean_f = raw_f.strip().replace("\\", "/").lstrip("./")
                        if clean_f not in planned_files:
                            planned_files.append(clean_f)
        except Exception:
            pass

    if not planned_files:
        return []

    ws_root = workspace_dir.resolve()
    missing_backlog: list[str] = []
    for pf in planned_files:
        try:
            cand = (ws_root / pf).resolve()
            if not cand.is_relative_to(ws_root) or not cand.is_file() or cand.stat().st_size == 0:
                missing_backlog.append(pf)
        except Exception:
            missing_backlog.append(pf)

    if not missing_backlog:
        return []

    batch_to_report = missing_backlog[:6]
    return [
        f"UNFINISHED PROJECT BACKLOG ({len(missing_backlog)} file(s) from contract.json are still missing on disk!): "
        f"Create {batch_to_report} using 'fs__write_file' with complete production logic!"
    ]


def _collect_local_py_modules(workspace_dir: Path) -> set[str]:
    local_names: set[str] = set()
    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".agent_memory"}
    for p in workspace_dir.rglob("*"):
        if any(part in ignored or part.startswith(".") for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() == ".py":
            local_names.add(p.stem.lower())
        elif p.is_dir():
            local_names.add(p.name.lower())
    return local_names


def _extract_declared_pkgs_from_pyproject(pyproject_file: Path) -> set[str]:
    pkgs: set[str] = set()
    try:
        data = tomllib.loads(pyproject_file.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return pkgs

    raw_specs: list[str] = []
    proj = data.get("project")
    if isinstance(proj, Mapping):
        if isinstance(proj.get("dependencies"), list):
            raw_specs.extend(str(x) for x in proj["dependencies"])
        opt = proj.get("optional-dependencies")
        if isinstance(opt, Mapping):
            for grp in opt.values():
                if isinstance(grp, list):
                    raw_specs.extend(str(x) for x in grp)

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, Mapping):
        for grp in dep_groups.values():
            if isinstance(grp, list):
                raw_specs.extend(str(x) for x in grp if isinstance(x, str))

    poetry_deps = data.get("tool", {}).get("poetry", {}).get("dependencies") if isinstance(data.get("tool"), Mapping) else None
    if isinstance(poetry_deps, Mapping):
        raw_specs.extend(str(k) for k in poetry_deps.keys() if str(k).lower() != "python")

    for spec_str in raw_specs:
        pkg = re.split(r"[=<>!~\[;\s]", spec_str.strip(), maxsplit=1)[0]
        if pkg:
            pkgs.add(_normalize_pkg_name(pkg))
    return pkgs


def _check_requirements_txt(workspace_dir: Path) -> list[str]:
    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".agent_memory"}
    pyproject_files = [
        p for p in sorted(workspace_dir.rglob("pyproject.toml"))
        if not any(part in ignored or part.startswith(".") for part in p.parts)
    ]
    req_files = [
        p for p in sorted(workspace_dir.rglob("requirements.txt"))
        if not any(part in ignored or part.startswith(".") for part in p.parts)
    ]

    if not pyproject_files and not req_files:
        return ["MISSING FILE: Neither 'pyproject.toml' (via 'uv init') nor 'requirements.txt' exists in workspace."]

    declared_pkgs: set[str] = set()
    for pf in pyproject_files:
        declared_pkgs |= _extract_declared_pkgs_from_pyproject(pf)

    for rf in req_files:
        lines = [
            line.split("#")[0].strip()
            for line in rf.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for line in lines:
            pkg = re.split(r"[=<>!~\[;\s]", line, maxsplit=1)[0]
            if pkg:
                declared_pkgs.add(_normalize_pkg_name(pkg))

    if not declared_pkgs:
        return ["EMPTY DEPENDENCIES: 'pyproject.toml' / 'requirements.txt' has no declared dependencies. Run 'uv add ...' via fs__run_check."]

    stdlib_names = set(getattr(sys, "stdlib_module_names", set()))
    local_mods = _collect_local_py_modules(workspace_dir)

    missing_imports: list[str] = []
    seen_missing: set[str] = set()

    for p in sorted(workspace_dir.rglob("*.py")):
        if any(part in ignored or part.startswith(".") for part in p.parts):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            top_mod: str | None = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top_mod = node.module.split(".")[0]

            if not top_mod:
                continue
            low_mod = top_mod.lower()
            if low_mod in stdlib_names or low_mod in local_mods or low_mod in seen_missing:
                continue

            norm_mod = _normalize_pkg_name(top_mod)
            candidates = (norm_mod, *_IMPORT_TO_PYPI_ALIASES.get(low_mod, ()))
            if not any(c in declared_pkgs for c in candidates):
                seen_missing.add(low_mod)
                rel = p.relative_to(workspace_dir).as_posix()
                missing_imports.append(
                    f"UNDECLARED DEPENDENCY: '{rel}' imports '{top_mod}', which is missing from pyproject.toml / requirements.txt (install via 'uv add {top_mod}')."
                )

    return missing_imports


def _run_pytest_safe(files_to_check: list[str], workspace_dir: Path) -> list[str]:
    test_files = [
        f
        for f in files_to_check
        if f.endswith(".py")
        and (Path(f).name.startswith("test_") or f.endswith("_test.py") or f.startswith("tests/"))
        and (workspace_dir / f).is_file()
    ]
    if not test_files:
        return []

    venv_py_candidates = [
        workspace_dir / "backend" / ".venv" / "Scripts" / "python.exe",
        workspace_dir / ".venv" / "Scripts" / "python.exe",
    ]
    proj_py = next((p for p in venv_py_candidates if p.is_file()), None)
    has_proj_venv = proj_py is not None
    has_pyproject = (workspace_dir / "backend" / "pyproject.toml").is_file() or (workspace_dir / "pyproject.toml").is_file()
    py_exe = str(proj_py) if proj_py is not None else sys.executable

    env = dict(os.environ)
    backend_dir = workspace_dir / "backend"
    env["PYTHONPATH"] = f"{backend_dir}{os.pathsep}{workspace_dir}" if backend_dir.is_dir() else str(workspace_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [py_exe, "-m", "pytest", "-q", "--tb=short", *test_files],
            cwd=str(workspace_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=25,
        )
    except subprocess.TimeoutExpired:
        return [f"PYTEST TIMEOUT: Running {test_files} exceeded 25s."]
    except Exception:
        return []

    if proc.returncode == 0:
        return []

    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    if "No module named pytest" in combined:
        if has_proj_venv or has_pyproject:
            return ["PYTEST NOT INSTALLED IN PROJECT VENV: Run `uv add --dev pytest httpx` via fs__run_check so tests actually run!"]
        return []

    m_mod = re.search(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]", combined)
    if m_mod and not has_proj_venv and not has_pyproject:
        missing_mod = m_mod.group(1).split(".")[0].lower()
        local_mods = _collect_local_py_modules(workspace_dir)
        if missing_mod not in local_mods:
            return []

    tail = combined[-800:] if len(combined) > 800 else combined
    return [f"PYTEST FAILED on {test_files}:\n{tail}"]


class DeterministicValidatorExecutor:
    def __init__(
        self,
        node_spec: ValidatorNode,
        schema_resolver: SchemaResolver | None = None,
        workspace_dir: Path | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.schema_resolver = schema_resolver
        self.workspace_dir = workspace_dir

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        errors: list[str] = []
        raw_dict: dict[str, Any] = dict(input_data) if isinstance(input_data, Mapping) else {"value": input_data}

        files_to_check: list[str] = []
        for field_name in ("created_files", "required_files", "files"):
            raw_files = raw_dict.get(field_name)
            if isinstance(raw_files, list):
                files_to_check.extend(str(f).strip() for f in raw_files if isinstance(f, str) and str(f).strip())

        if not files_to_check and isinstance(raw_dict.get("items"), list):
            for raw_item in raw_dict["items"]:
                if isinstance(raw_item, str) and _looks_like_file_path(raw_item):
                    files_to_check.append(raw_item.strip())

        if not files_to_check and isinstance(raw_dict.get("previous_output"), Mapping):
            prev_out = raw_dict["previous_output"]
            for field_name in ("created_files", "required_files", "files"):
                raw_files = prev_out.get(field_name)
                if isinstance(raw_files, list):
                    files_to_check.extend(str(f).strip() for f in raw_files if isinstance(f, str) and str(f).strip())

        files_to_check = list(dict.fromkeys(files_to_check))
        reported_files = list(files_to_check)

        if self.workspace_dir is not None and self.workspace_dir.is_dir():
            ignored_dirs = {
                ".git",
                ".agent_memory",
                "node_modules",
                ".venv",
                "venv",
                "__pycache__",
                ".pytest_cache",
                "dist",
                "build",
            }
            for wp in sorted(self.workspace_dir.rglob("*")):
                if wp.is_file() and wp.suffix.lower() in (".py", ".ts", ".tsx", ".js", ".jsx", ".sql", ".json"):
                    if not any(part in ignored_dirs or part.startswith(".") for part in wp.parts):
                        rel_wp = wp.relative_to(self.workspace_dir).as_posix()
                        if rel_wp not in files_to_check:
                            files_to_check.append(rel_wp)

        if files_to_check and self.workspace_dir is not None:
            ws_dir = self.workspace_dir

            def _run_all_workspace_checks() -> list[str]:
                local_errors: list[str] = []
                for rel_path in files_to_check:
                    try:
                        resolved = safe_resolve_path_within_workspace(
                            rel_path,
                            ws_dir,
                            must_exist=True,
                        )
                        if not resolved.is_file():
                            local_errors.append(f"Missing file: '{rel_path}' is not a regular file.")
                        elif resolved.stat().st_size == 0:
                            local_errors.append(f"Empty file: '{rel_path}' has 0 bytes.")
                        elif resolved.suffix.lower() == ".py":
                            try:
                                compile(resolved.read_text(encoding="utf-8", errors="replace"), rel_path, "exec")
                            except SyntaxError as exc:
                                local_errors.append(f"Python syntax error in '{rel_path}' line {exc.lineno}: {exc.msg}")
                    except Exception as exc:
                        local_errors.append(f"File check failed on '{rel_path}': {exc}")

                local_errors.extend(_audit_specific_files_ast(files_to_check, ws_dir))
                local_errors.extend(_check_typescript_consistency(ws_dir))

                if "qa_validator" in key.node_id or "final_validator" in key.node_id:
                    local_errors.extend(_check_frontend_build(ws_dir))

                if (
                    "qa_validator" in key.node_id
                    or "final_validator" in key.node_id
                    or "infra" in key.node_id
                    or "devops" in key.node_id
                    or any("dockerfile" in f.lower() or "docker-compose" in f.lower() for f in reported_files)
                ):
                    local_errors.extend(_check_docker_files(ws_dir))

                is_final_qa = "qa_validator" in key.node_id or "final_validator" in key.node_id
                if (
                    is_final_qa
                    or (
                        ("code_validator" in key.node_id or "domain_validator" in key.node_id or "slice_validator" in key.node_id)
                        and "frontend" not in key.node_id.lower()
                        and (
                            "backend" in key.node_id.lower()
                            or "slice" in key.node_id.lower()
                            or any("/api/" in f or "routers/" in f or "/endpoints/" in f for f in reported_files)
                        )
                    )
                ):
                    local_errors.extend(_check_frontend_backend_api_contracts(ws_dir, check_global_contract=is_final_qa))

                if is_final_qa or "code_validator" in key.node_id or "slice_validator" in key.node_id:
                    local_errors.extend(_check_requirements_txt(ws_dir))

                local_errors.extend(_run_pytest_safe(reported_files if not is_final_qa else files_to_check, ws_dir))
                local_errors.extend(run_universal_verification(ws_dir))
                return local_errors

            errors.extend(await asyncio.to_thread(_run_all_workspace_checks))

        data_dict: dict[str, Any] = {
            k: v
            for k, v in raw_dict.items()
            if k not in (
                "initial_task",
                "task",
                "previous_output",
                "upstream",
                "review",
                "user_feedback",
                "principal_instructions",
            )
        }
        if isinstance(data_dict.get("summary"), str) and len(data_dict["summary"]) > 1500:
            data_dict["summary"] = data_dict["summary"][:1500] + "..."

        if self.schema_resolver is not None and self.node_spec.output_schema is not None:
            schema = self.schema_resolver.resolve(self.node_spec.output_schema)
            props = schema.get("properties", {}) if isinstance(schema, Mapping) else {}
            if "valid" in props or "verdict" in props:
                if errors:
                    data_dict["valid"] = False
                    data_dict["verdict"] = "fail"
                    data_dict["errors"] = [str(e)[:600] for e in errors[:10]]
                    data_dict["feedback"] = "\n".join(errors[:8])[:3500]
                else:
                    preview = ", ".join(files_to_check[:15])
                    more = f" (+{len(files_to_check) - 15} more)" if len(files_to_check) > 15 else ""
                    data_dict["valid"] = True
                    data_dict["verdict"] = "pass"
                    data_dict["errors"] = []
                    data_dict["feedback"] = f"Validation passed successfully for {len(files_to_check)} file(s): {preview}{more}"

        validate_against_schema(
            data=data_dict if isinstance(input_data, Mapping) else input_data,
            schema_ref=self.node_spec.output_schema,
            resolver=self.schema_resolver,
            node_id=key.node_id,
        )
        return data_dict if isinstance(input_data, Mapping) else input_data
