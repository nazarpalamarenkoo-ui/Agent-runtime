from enum import StrEnum
from pathlib import Path
from typing import Final

WINDOWS_RESERVED_NAMES: Final[frozenset[str]] = frozenset({
    "con", "prn", "aux", "nul",
    "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
    "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
    "conin$", "conout$",
})


class SecurityViolation(Exception):
    """A basic exception to the runtime security policy violation."""


class UnsupportedPlatformError(SecurityViolation):
    """Raised when running on an unsupported operating system (fail-closed on non-Windows)."""


class PathJailViolation(SecurityViolation):
    """A violation of the path jail, attempting to access paths outside the allowed workspace."""


class DenylistViolation(SecurityViolation):
    """An attempt to access sensitive system files or secrets."""


class CommandDenied(SecurityViolation):
    """A command denied by the security policy (not in allowlist)."""


class CommandRequiresApproval(SecurityViolation):
    """A command that executes repository code and requires mandatory human approval."""
    def __init__(self, command: str, executable: Path, reason: str) -> None:
        super().__init__(f"Command '{command}' ({executable}) requires human approval: {reason}")
        self.command = command
        self.executable = executable
        self.reason = reason