import json
import os
from pathlib import Path
import tempfile
import time

import psutil
from pydantic import Field

from agent_runtime.contracts.base import StrictFiniteFloat, StrictInt, StrictModel, UtcDatetime
from agent_runtime.daemon.paths import control_json_path

class ControlInfo(StrictModel):
    """Live daemon metadata stored in control.json (contains no secrets or tokens)."""
    
    pid: StrictInt = Field(ge=1)
    create_time: StrictFiniteFloat
    host: str = "127.0.0.1"
    port: StrictInt = Field(ge=1, le=65535)
    started_at: UtcDatetime
    version: str = "0.1.0"
    
    
def is_daemon_process_alive(info: ControlInfo) -> bool:
    """Checks by (PID, create_time) whether the daemon OS process is alive."""
    try:
        proc = psutil.Process(info.pid)
        if not proc.is_running():
            return False
        return abs(proc.create_time() - float(info.create_time)) < 1.5
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    
def write_control_file_atomic(runtime_home: Path, info: ControlInfo) -> Path:
    """Atomically writes control.json via temp file and os.replace with Windows retries."""
    
    runtime_home.mkdir(parents=True, exist_ok=True)
    target = control_json_path(runtime_home)
    payload_str = json.dumps(info.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    
    fd, temp_name = tempfile.mkstemp(
        dir=str(runtime_home),
        prefix='control_',
        suffix='.tmp'
    )
    temp_path = Path(temp_name)
    
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(payload_str)
            f.flush()
            os.fsync(f.fileno())
        
        last_err: PermissionError | None = None
        
        for _ in range(15):
            try:
                os.replace(temp_path, target)
                return target
            except PermissionError as err:
                last_err = err
                time.sleep(0.05)
        
        if last_err is not None:
            raise last_err
        return target
    except BaseException:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise
    
def read_control_file(runtime_home: Path) -> ControlInfo | None:
    """Reads and validates control.json, returning None if missing or corrupted."""
    target = control_json_path(runtime_home)
    if not target.exists():
        return None

    for _ in range(5):
        try:
            raw = target.read_text(encoding="utf-8")
            return ControlInfo.model_validate_json(raw)
        except PermissionError:
            time.sleep(0.03)
        except Exception:
            return None
    return None


def remove_control_file(runtime_home: Path) -> None:
    """Safely removes control.json on daemon shutdown."""
    target = control_json_path(runtime_home)
    for _ in range(10):
        try:
            if target.exists():
                target.unlink()
            return
        except PermissionError:
            time.sleep(0.05)
        except FileNotFoundError:
            return            