import ctypes
import os
from pathlib import Path
import stat
import sys

if sys.platform == "win32":
    from ctypes import wintypes

from agent_runtime.security.contracts import (
    WINDOWS_RESERVED_NAMES,
    PathJailViolation,
    UnsupportedPlatformError,
)
from agent_runtime.security.denylist import check_secret_denylist


def is_windows_reserved_device_name(name: str) -> bool:
    base = name.split(".")[0].lower().strip()
    return base in WINDOWS_RESERVED_NAMES


def is_git_internal_path(target_path: Path, workspace_root: Path | None = None) -> bool:
    """Returns True if the path targets internal .git metadata."""
    parts_to_check = target_path.parts
    if workspace_root is not None:
        try:
            norm_root = Path(os.path.normcase(str(workspace_root.resolve())))
            norm_target = Path(os.path.normcase(str(target_path.resolve())))
            rel = norm_target.relative_to(norm_root)
            parts_to_check = rel.parts
        except ValueError:
            pass
    return any(p.lower().rstrip(". ") == ".git" for p in parts_to_check)


def _is_reparse_point_or_symlink(p: Path) -> bool:
    """Detects symlinks and Windows NTFS junctions/reparse points."""
    try:
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode):
            return True
        if getattr(st, "st_reparse_tag", 0) != 0:
            return True
        return False
    except OSError:
        return False


def safe_resolve_path_within_workspace(
    untrusted_path: str | Path,
    workspace_root: Path,
    *,
    must_exist: bool = False,
) -> Path:
    if sys.platform != "win32":
        raise UnsupportedPlatformError("Path jail verification currently supports only Windows platform (win32)")

    path_str = str(untrusted_path)
    if not path_str or not path_str.strip():
        raise PathJailViolation("Path cannot be empty")

    if "\0" in path_str:
        raise PathJailViolation("Null bytes in path are strictly forbidden")

    if Path(path_str).is_absolute() or path_str.startswith(("/", "\\")):
        raise PathJailViolation(f"Absolute paths are forbidden: '{path_str}'")

    if ":" in path_str:
        raise PathJailViolation(f"Colons / Alternate Data Streams (ADS) are forbidden in relative path: '{path_str}'")

    root = workspace_root.resolve()

    parts = Path(path_str).parts
    for part in parts:
        if is_windows_reserved_device_name(part):
            raise PathJailViolation(f"Access to Windows reserved device name '{part}' is forbidden")

        if part not in (".", "..") and (part.endswith(".") or part.endswith(" ") or part.startswith(" ")):
            raise PathJailViolation(f"Windows path segment '{part}' cannot end with a dot or space")

    target_candidate = root / path_str.strip()
    try:
        resolved_candidate = target_candidate.resolve(strict=must_exist)
    except FileNotFoundError:
        resolved_candidate = target_candidate.resolve()

    norm_root = Path(os.path.normcase(str(root)))
    norm_candidate = Path(os.path.normcase(str(resolved_candidate)))
    try:
        if not norm_candidate.is_relative_to(norm_root):
            raise PathJailViolation(f"Security violation: path '{path_str}' escapes workspace directory '{root}'")
    except ValueError:
        raise PathJailViolation(f"Security violation: path '{path_str}' escapes workspace directory '{root}'")

    if must_exist and not resolved_candidate.exists():
        raise FileNotFoundError(f"File not found: '{path_str}'")

    return resolved_candidate


def get_final_path_from_handle_windows(handle: int) -> Path:
    """Resolves the canonical path from an open Windows file handle (TOCTOU guard)."""
    if sys.platform != "win32":
        raise UnsupportedPlatformError("Handle path resolution is only supported on Windows")

    FILE_NAME_NORMALIZED = 0x0
    VOLUME_NAME_DOS = 0x0
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    kernel32.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD

    buf = ctypes.create_unicode_buffer(1024)
    res = kernel32.GetFinalPathNameByHandleW(handle, buf, 1024, VOLUME_NAME_DOS | FILE_NAME_NORMALIZED)
    if res == 0:
        raise OSError(f"GetFinalPathNameByHandleW failed: {ctypes.get_last_error()}")
    if res > 1024:
        buf = ctypes.create_unicode_buffer(res)
        res = kernel32.GetFinalPathNameByHandleW(handle, buf, res, VOLUME_NAME_DOS | FILE_NAME_NORMALIZED)
        if res == 0:
            raise OSError(f"GetFinalPathNameByHandleW failed: {ctypes.get_last_error()}")

    raw_path = buf.value
    if raw_path.startswith("\\\\?\\UNC\\"):
        raw_path = "\\\\" + raw_path[8:]
    elif raw_path.startswith("\\\\?\\"):
        raw_path = raw_path[4:]
    return Path(raw_path)


def _get_real_path_from_fd_posix(fd: int, fallback: Path) -> Path:
    """Resolves the canonical path of an open file descriptor on Linux (/proc/self/fd) or POSIX."""
    if sys.platform.startswith("linux"):
        proc_fd = f"/proc/self/fd/{fd}"
        if os.path.exists(proc_fd):
            return Path(os.readlink(proc_fd))
    return fallback.resolve()


def safe_open_read(
    file_path: Path | str,
    workspace_root: Path,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    runtime_home: Path | None = None,
) -> str:
    """Open-then-verify reader checking canonical handle path on Windows and Linux/POSIX."""
    canonical_check = safe_resolve_path_within_workspace(file_path, workspace_root, must_exist=True)
    root = workspace_root.resolve()

    if sys.platform == "win32":
        import msvcrt
        fd = os.open(canonical_check, os.O_RDONLY | os.O_BINARY)
    else:
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(canonical_check, open_flags)
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise ValueError(f"File size ({st.st_size}B) exceeds limit ({max_bytes}B)")

        if sys.platform == "win32":
            os_handle = msvcrt.get_osfhandle(fd)
            real_open_path = get_final_path_from_handle_windows(os_handle)
        else:
            real_open_path = _get_real_path_from_fd_posix(fd, canonical_check)
        norm_root = Path(os.path.normcase(str(root)))
        norm_real = Path(os.path.normcase(str(real_open_path)))

        if not norm_real.is_relative_to(norm_root):
            raise PathJailViolation(f"TOCTOU violation: open file handle points outside workspace: '{real_open_path}'")

        check_secret_denylist(real_open_path, runtime_home=runtime_home)

        raw_bytes = os.read(fd, max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"File size ({len(raw_bytes)}B) exceeds limit ({max_bytes}B)")

        return raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
    finally:
        os.close(fd)


def safe_open_write(
    file_path: Path | str,
    content: str,
    workspace_root: Path,
    *,
    max_bytes: int = 512 * 1024,
    runtime_home: Path | None = None,
) -> int:
    """Open-then-verify writer blocking .git/denylist/symlinks and verifying handle before truncating."""
    raw_parts = Path(str(file_path)).parts
    if any(p.lower().rstrip(". ") == ".git" for p in raw_parts):
        raise PathJailViolation("Security violation: writing into '.git' directory is strictly forbidden")

    canonical_target = safe_resolve_path_within_workspace(file_path, workspace_root, must_exist=False)
    root = workspace_root.resolve()

    if is_git_internal_path(canonical_target, root):
        raise PathJailViolation("Security violation: writing into '.git' directory is strictly forbidden")

    check_secret_denylist(canonical_target, runtime_home=runtime_home)

    normalized_text = content.replace("\r\n", "\n")
    raw_bytes = normalized_text.encode("utf-8")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Write content size ({len(raw_bytes)}B) exceeds limit ({max_bytes}B)")

    # Verify and create parent directories inside workspace without traversing symlinks/junctions
    rel_parts = Path(str(file_path).strip()).parts
    cur_dir = root
    for seg in rel_parts[:-1]:
        if seg in ("", "."):
            continue
        cur_dir = cur_dir / seg
        if cur_dir.exists() or _is_reparse_point_or_symlink(cur_dir):
            if _is_reparse_point_or_symlink(cur_dir):
                raise PathJailViolation(f"Security violation: directory segment '{seg}' is a symlink or junction")
            if not cur_dir.is_dir():
                raise PathJailViolation(f"Path segment '{seg}' is not a directory")
        else:
            cur_dir.mkdir(exist_ok=True)

    if canonical_target.exists() or _is_reparse_point_or_symlink(canonical_target):
        if _is_reparse_point_or_symlink(canonical_target):
            raise PathJailViolation(f"Security violation: target file '{file_path}' is a symlink or reparse point")
        if canonical_target.is_dir():
            raise IsADirectoryError(f"Target '{file_path}' is a directory, not a file")

    # Open without O_TRUNC so TOCTOU replacement cannot truncate another file before handle check
    if sys.platform == "win32":
        import msvcrt
        fd = os.open(canonical_target, os.O_WRONLY | os.O_CREAT | os.O_BINARY, 0o600)
    else:
        open_flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(canonical_target, open_flags, 0o600)
    try:
        if sys.platform == "win32":
            os_handle = msvcrt.get_osfhandle(fd)
            real_open_path = get_final_path_from_handle_windows(os_handle)
        else:
            real_open_path = _get_real_path_from_fd_posix(fd, canonical_target)
        norm_root = Path(os.path.normcase(str(root)))
        norm_real = Path(os.path.normcase(str(real_open_path)))

        if not norm_real.is_relative_to(norm_root):
            raise PathJailViolation(f"TOCTOU violation: open write handle points outside workspace: '{real_open_path}'")

        if is_git_internal_path(real_open_path, root):
            raise PathJailViolation("Security violation: open write handle points inside '.git' directory")

        check_secret_denylist(real_open_path, runtime_home=runtime_home)

        # Truncate and write only after kernel handle verification succeeds
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        total_written = 0
        while total_written < len(raw_bytes):
            written = os.write(fd, raw_bytes[total_written:])
            if written == 0:
                raise OSError("os.write wrote 0 bytes")
            total_written += written
        os.fsync(fd)
        return total_written
    finally:
        os.close(fd)