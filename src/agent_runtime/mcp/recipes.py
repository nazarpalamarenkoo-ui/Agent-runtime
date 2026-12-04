from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Final

from agent_runtime.contracts.base import SpecId
from agent_runtime.mcp.contracts import McpRecipe, McpRecipeFile
from agent_runtime.validation.issues import Issue, IssueCode, ValidationReport, error
from agent_runtime.validation.json_io import (
    FileReadError,
    FileTooLarge,
    InvalidEncoding,
    loads_strict,
    read_text_limited,
)

MAX_MCP_FILE_BYTES: Final[int] = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ResolvedRecipe:
    recipe: McpRecipe
    resolved_executable: Path


@dataclass(frozen=True, slots=True)
class McpRecipesLoadResult:
    recipes: dict[SpecId, ResolvedRecipe]
    report: ValidationReport

    @property
    def ok(self) -> bool:
        return self.report.ok


def compute_executable_sha256(exec_path: Path) -> str:
    h = hashlib.sha256()
    with exec_path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def safe_find_executable(cmd: str, *, workspace_dir: Path | None = None) -> tuple[Path | None, str | None]:
    cmd_path = Path(cmd)

    if len(cmd_path.parts) > 1:
        target = cmd_path.absolute()
        if not target.is_file():
            return None, f"Specified executable path '{cmd}' does not exist or is not a file."
        if workspace_dir:
            try:
                if target.is_relative_to(workspace_dir.absolute()):
                    return None, f"Security violation: executable '{target}' is located inside workspace."
            except ValueError:
                pass
        return target, None

    path_env = os.environ.get("PATH", "")
    cwd_path = Path.cwd().resolve()
    ws_path = workspace_dir.resolve() if workspace_dir else None

    pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";") if os.name == "nt" else [""]

    for directory in path_env.split(os.pathsep):
        if not directory.strip():
            continue
        dir_p = Path(directory).resolve()

        if dir_p == cwd_path:
            continue
        if ws_path and dir_p == ws_path:
            continue

        for ext in pathext:
            candidate = Path(directory) / f"{cmd}{ext}"
            if candidate.is_file() and os.access(candidate, os.X_OK):
                abs_candidate = candidate.absolute()
                if ws_path:
                    try:
                        if abs_candidate.is_relative_to(ws_path):
                            return None, f"Security violation: executable '{abs_candidate}' is inside workspace."
                    except ValueError:
                        pass
                return abs_candidate, None

    return None, f"Executable '{cmd}' was not found in system PATH (excluding CWD)."


def load_mcp_recipes_file(file_path: Path | str, *, workspace_dir: Path | None = None) -> McpRecipesLoadResult:
    path = Path(file_path)
    issues: list[Issue] = []

    if not path.exists():
        return McpRecipesLoadResult(recipes={}, report=ValidationReport())

    try:
        raw_text = read_text_limited(path, MAX_MCP_FILE_BYTES)
    except FileTooLarge as err:
        return McpRecipesLoadResult(recipes={}, report=ValidationReport.from_issues([error(IssueCode.file_too_large, (), str(err))]))
    except InvalidEncoding as err:
        return McpRecipesLoadResult(recipes={}, report=ValidationReport.from_issues([error(IssueCode.invalid_encoding, (), str(err))]))
    except FileReadError as err:
        return McpRecipesLoadResult(recipes={}, report=ValidationReport.from_issues([error(IssueCode.file_unreadable, (), str(err))]))

    try:
        data, duplicates = loads_strict(raw_text)
    except Exception as err:
        return McpRecipesLoadResult(recipes={}, report=ValidationReport.from_issues([error(IssueCode.invalid_json, (), str(err))]))

    if duplicates:
        return McpRecipesLoadResult(
            recipes={},
            report=ValidationReport.from_issues([
                error(IssueCode.duplicate_json_key, (), f"Duplicate key '{k}' in mcp_servers.json") for k in duplicates
            ]),
        )

    try:
        parsed_file = McpRecipeFile.model_validate(data)
    except Exception as exc:
        return McpRecipesLoadResult(recipes={}, report=ValidationReport.from_issues([error(IssueCode.schema_error, (), str(exc))]))

    resolved: dict[SpecId, ResolvedRecipe] = {}

    for slug, recipe in parsed_file.recipes.items():
        exec_path, err_msg = safe_find_executable(recipe.command, workspace_dir=workspace_dir)
        if exec_path is None:
            issues.append(error(IssueCode.unknown_node, ("recipes", slug, "command"), err_msg or "Executable not found"))
            continue

        # Verify executable SHA-256 against pinned recipe hash if present
        if recipe.content_hash is not None:
            try:
                actual_hash = compute_executable_sha256(exec_path)
            except OSError as exc:
                issues.append(error(IssueCode.file_unreadable, ("recipes", slug, "command"), f"Cannot read executable '{exec_path}': {exc}"))
                continue
            if actual_hash != recipe.content_hash.lower():
                issues.append(
                    error(
                        IssueCode.schema_error,
                        ("recipes", slug, "content_hash"),
                        f"Security violation: executable '{exec_path}' SHA-256 ({actual_hash[:12]}...) "
                        f"does not match confirmed recipe hash ({recipe.content_hash[:12]}...). Re-add recipe via 'agentctl mcp add'.",
                    )
                )
                continue

        resolved[slug] = ResolvedRecipe(recipe=recipe, resolved_executable=exec_path)

    return McpRecipesLoadResult(recipes=resolved, report=ValidationReport.from_issues(issues))