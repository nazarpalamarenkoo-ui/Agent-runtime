import ctypes
import os
import signal
import sys
from typing import Any

from agent_runtime.security.contracts import UnsupportedPlatformError

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9
PR_SET_PDEATHSIG = 1

KERNEL32: Any = None

if sys.platform == "win32":
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryLimit", ctypes.c_size_t),
            ("PeakJobMemoryLimit", ctypes.c_size_t),
        ]

    # Module-level WinDLL instance with explicit function signatures
    KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    KERNEL32.OpenProcess.restype = wintypes.HANDLE
    KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    KERNEL32.CloseHandle.restype = wintypes.BOOL


def set_linux_pdeathsig(sig: int = int(signal.SIGKILL) if hasattr(signal, "SIGKILL") else 9) -> None:
    """Configures PR_SET_PDEATHSIG on Linux so child processes die if the parent daemon crashes."""
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, sig)
    except OSError:
        pass


def terminate_process_group_posix(pid: int) -> None:
    """Sends SIGTERM then SIGKILL to a POSIX process group."""
    if sys.platform == "win32":
        return
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass


class WindowsJobObject:
    """Manages a Windows Job Object to terminate child process trees automatically."""

    def __init__(self) -> None:
        if sys.platform != "win32" or KERNEL32 is None:
            raise UnsupportedPlatformError("WindowsJobObject is only supported on Windows")

        self.handle: Any = KERNEL32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

        res = KERNEL32.SetInformationJobObject(
            self.handle,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not res:
            err = ctypes.get_last_error()
            KERNEL32.CloseHandle(self.handle)
            self.handle = None
            raise OSError(f"SetInformationJobObject failed: {err}")

    def assign_process(self, pid: int) -> bool:
        """Assigns a process PID to the Job Object."""
        if not self.handle or sys.platform != "win32" or KERNEL32 is None:
            return False

        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001

        proc_handle = KERNEL32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        if not proc_handle:
            return False

        try:
            return bool(KERNEL32.AssignProcessToJobObject(self.handle, proc_handle))
        finally:
            KERNEL32.CloseHandle(proc_handle)

    def close(self) -> None:
        if self.handle and sys.platform == "win32" and KERNEL32 is not None:
            KERNEL32.CloseHandle(self.handle)
            self.handle = None


_RUNTIME_ROOT_JOB: WindowsJobObject | None = None


def init_runtime_job_object() -> WindowsJobObject | None:
    """Assigns the root Python process to a KILL_ON_JOB_CLOSE Job Object."""
    global _RUNTIME_ROOT_JOB
    if sys.platform == "win32" and _RUNTIME_ROOT_JOB is None:
        import os
        try:
            job = WindowsJobObject()
            if job.assign_process(os.getpid()):
                _RUNTIME_ROOT_JOB = job
        except Exception:
            pass
    return _RUNTIME_ROOT_JOB