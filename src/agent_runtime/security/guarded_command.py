import os
from pathlib import Path
from typing import Final, Sequence

from agent_runtime.security.contracts import (
    CommandDenied,
    CommandRequiresApproval,
    UnsupportedPlatformError,
)

SAFE_READONLY_COMMANDS: Final[frozenset[str]] = frozenset({
    "whoami", "echo"
})

CODE_EXECUTION_BINARIES: Final[frozenset[str]] = frozenset({
    "python", "python3", "python3.11", "python3.12", "pytest", "alembic",
    "node", "npm", "npx", "tsc", "vite",
    "docker", "docker-compose",
    "cargo", "dotnet", "bash", "sh", "powershell", "pwsh", "cmd",
    "pip", "uv", "make", "curl", "java", "ruff", "flake8",
})

FORBIDDEN_GIT_FLAGS: Final[tuple[str, ...]] = (
    "core.hookspath",
    "core.pager",
    "core.editor",
    "sequence.editor",
    "diff.external",
)

# BatBadBut protection for .cmd/.bat
BAT_INJECTION_CHARS: Final[tuple[str, ...]] = ("&", "%", "^", '"', "\n", "\r", "|", "<", ">")


def validate_guarded_command(
    command_argv: Sequence[str] | str,
    *,
    workspace_dir: Path | None = None,
    allowlist_executables: set[str] | None = None,
    allow_unsupervised: bool = False,
) -> tuple[Path, bool]:
    if isinstance(command_argv, str):
        parts = command_argv.strip().split()
    else:
        parts = list(command_argv)

    if not parts:
        raise CommandDenied("Command argv cannot be empty")

    raw_command = parts[0].strip()

    # Disallow path separators: command must be a bare executable name
    if "/" in raw_command or "\\" in raw_command or ":" in raw_command:
        raise CommandDenied(f"Path separators are forbidden in command name '{raw_command}'. Bare command names only.")

    binary_name = raw_command.lower()

    # Disallow shell metacharacters
    for arg in parts:
        for sep in (";", "&&", "||", "|", "`", ">", "<"):
            if sep in arg:
                raise CommandDenied(f"Chaining metacharacter '{sep}' is forbidden in guarded mode")

    approved_set = allowlist_executables if allowlist_executables is not None else (SAFE_READONLY_COMMANDS | CODE_EXECUTION_BINARIES | {"git"})
    raw_stem = Path(binary_name).stem.lower()
    if binary_name not in approved_set and raw_stem not in approved_set:
        raise CommandDenied(f"Default-deny: binary '{binary_name}' is not in approved allowlist")

    # Manual PATH lookup excluding CWD/workspace, honoring PATHEXT on Windows
    safe_path_env = os.environ.get("PATH", "")
    cwd_str = os.path.normcase(os.getcwd())
    ws_str = os.path.normcase(str(workspace_dir.resolve())) if workspace_dir else None

    pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")

    resolved_path: Path | None = None
    for directory in safe_path_env.split(os.pathsep):
        if not directory.strip() or directory == ".":
            continue
        norm_dir = os.path.normcase(str(Path(directory).resolve()))
        if norm_dir == cwd_str or (ws_str and norm_dir == ws_str):
            continue

        for ext in [""] + pathext:
            candidate = Path(directory) / f"{binary_name}{ext}"
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved_path = candidate.resolve()
                break
        if resolved_path:
            break

    if not resolved_path:
        raise CommandDenied(f"Executable '{binary_name}' was not found in system PATH (excluding CWD)")

    exec_path = resolved_path
    base_name = exec_path.stem.lower()

    if base_name not in approved_set:
        raise CommandDenied(f"Default-deny: binary '{base_name}' is not in approved allowlist")

    if workspace_dir:
        norm_ws = Path(os.path.normcase(str(workspace_dir.resolve())))
        norm_exec = Path(os.path.normcase(str(exec_path)))
        if norm_exec.is_relative_to(norm_ws):
            raise CommandDenied(f"Security violation: executable '{exec_path}' is inside workspace directory")

    # BatBadBut guard: reject special characters in args for .cmd/.bat binaries
    if exec_path.suffix.lower() in (".cmd", ".bat"):
        for arg in parts[1:]:
            for ch in BAT_INJECTION_CHARS:
                if ch in arg:
                    raise CommandDenied(f"Security violation (BatBadBut): forbidden character '{ch}' in arguments for {exec_path.name}")

    if base_name == "git":
        full_line = " ".join(parts).lower()
        for flag in FORBIDDEN_GIT_FLAGS:
            if flag in full_line:
                raise CommandDenied(f"Dangerous git configuration flag '{flag}' is forbidden")

    requires_approval = False
    if base_name in CODE_EXECUTION_BINARIES or (base_name == "git" and len(parts) > 1 and parts[1].lower() in ("commit", "checkout", "push", "merge", "rebase")):
        requires_approval = True
        if not allow_unsupervised:
            raise CommandRequiresApproval(
                " ".join(parts),
                exec_path,
                f"Binary '{base_name}' executes repository code and requires explicit human approval.",
            )

    return exec_path, requires_approval