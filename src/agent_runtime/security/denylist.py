import fnmatch
import os
from pathlib import Path

from agent_runtime.security.contracts import DenylistViolation

DEFAULT_DENIED_PATTERNS: tuple[str, ...] = (
    ".env*",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.p12",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    ".git/config",
    ".git/credentials",
    ".git-credentials",
    "credentials.json",
    "service_account*.json",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "*.tfstate*",
    "*.kdbx",
    "*kubeconfig*",
)

ALLOWED_DENYLIST_EXCEPTIONS: frozenset[str] = frozenset({
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
})


def is_path_in_denylist(
    target_path: Path,
    *,
    runtime_home: Path | None = None,
    custom_patterns: tuple[str, ...] = DEFAULT_DENIED_PATTERNS,
) -> tuple[bool, str]:
    canonical = target_path.resolve()
    name = canonical.name.lower()

    # Allow public sample config files
    if name in ALLOWED_DENYLIST_EXCEPTIONS:
        return False, ""

    # 1. Protect runtime_home directory (SQLite DB, configs, discovery)
    if runtime_home is not None:
        try:
            norm_home = Path(os.path.normcase(str(runtime_home.resolve())))
            norm_target = Path(os.path.normcase(str(canonical)))
            if norm_target.is_relative_to(norm_home):
                return True, f"Access to runtime_home internal directory is forbidden: '{target_path}'"
        except ValueError:
            pass

    # 2. Protect user credential directories (~/.ssh, ~/.aws)
    user_home = Path.home().resolve()
    try:
        norm_user = Path(os.path.normcase(str(user_home)))
        norm_target = Path(os.path.normcase(str(canonical)))
        ssh_dir = norm_user / ".ssh"
        aws_dir = norm_user / ".aws"
        if norm_target.is_relative_to(ssh_dir):
            return True, f"Access to SSH keys directory (~/.ssh) is forbidden: '{target_path}'"
        if norm_target.is_relative_to(aws_dir):
            return True, f"Access to AWS credentials directory (~/.aws) is forbidden: '{target_path}'"
    except (ValueError, RuntimeError):
        pass

    # 3. Check denied extensions and path patterns
    for pattern in custom_patterns:
        if "/" in pattern:
            path_str = str(canonical).replace("\\", "/").lower()
            if pattern.lower() in path_str:
                return True, f"Path matches sensitive pattern '{pattern}'"
        elif fnmatch.fnmatch(name, pattern.lower()):
            return True, f"File '{name}' matches sensitive secret pattern '{pattern}'"

    path_parts = [p.lower() for p in canonical.parts]
    if ".git" in path_parts and any(p in ("config", "credentials", "hooks") for p in path_parts):
        return True, "Access to .git/config, credentials, or hooks is denied"

    return False, ""


def check_secret_denylist(
    target_path: Path,
    *,
    runtime_home: Path | None = None,
    allowlist_override: set[Path] | None = None,
) -> None:
    canonical = target_path.resolve()
    if allowlist_override and canonical in allowlist_override:
        return

    denied, reason = is_path_in_denylist(canonical, runtime_home=runtime_home)
    if denied:
        raise DenylistViolation(f"Secret Access Denied: {reason}")