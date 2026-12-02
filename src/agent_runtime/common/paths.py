from pathlib import Path
from agent_runtime.security.contracts import PathJailViolation
from agent_runtime.security.path_jail import safe_resolve_path_within_workspace

__all__ = ["PathJailViolation", "safe_resolve_workspace_path"]


def safe_resolve_workspace_path(untrusted_path: str, workspace_root: Path) -> Path:
    """Canonical single-source workspace resolver delegating to security.path_jail."""
    return safe_resolve_path_within_workspace(untrusted_path, workspace_root)