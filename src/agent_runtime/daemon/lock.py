import os
from pathlib import Path
import sys
import time

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from agent_runtime.daemon.discovery import ControlInfo, read_control_file
from agent_runtime.daemon.paths import daemon_lock_path

class DaemonAlreadyRunningError(Exception):
    """Raised when daemon.lock is held by another live daemon process."""
    
    def __init__(self, lock_path: Path, control_info: ControlInfo):
        self.lock_path = lock_path
        self.control_info = control_info
        
        if control_info is not None:
            msg = (
                f"Daemon is already running (PID={control_info.pid}, "
                f"endpoint=http://{control_info.host}:{control_info.port}, "
                f"started_at={control_info.started_at.isoformat()})."
            )
        else:
            msg = f"Daemon is already running (lock held on '{lock_path}')."
        super().__init__(msg)

class DaemonLock:
    """Holds an exclusive OS lock on daemon.lock released automatically by the kernel on exit."""
    
    def __init__(self, runtime_home: Path):
        self.runtime_home = runtime_home.resolve()
        self.lock_path = daemon_lock_path(self.runtime_home)
        self._fd: int | None = None
        
    @property
    def is_locked(self) -> bool:
        return self._fd is not None
    
    def acquire(self, timeout: float = 5.0, retry_interval: float = 0.1) -> None:
        """Attempts to acquire daemon.lock within timeout seconds, or raises DaemonAlreadyRunningError."""
        
        if self._fd is not None:
            return 
        
        self.runtime_home.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                os.chmod(self.runtime_home, 0o700)
            except OSError:
                pass
        deadline = time.monotonic() + max(0.0, timeout)
        
        while True:
            fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o600)
            
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b'L')
                os.lseek(fd, 0, os.SEEK_SET)
                
                if sys.platform == "win32":
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd = fd
                return
            except OSError:
                os.close(fd)
                if time.monotonic() >= deadline:
                    info = read_control_file(self.runtime_home)
                    raise DaemonAlreadyRunningError(self.lock_path, info)
                time.sleep(retry_interval)
                     
    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if sys.platform == "win32":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "DaemonLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()