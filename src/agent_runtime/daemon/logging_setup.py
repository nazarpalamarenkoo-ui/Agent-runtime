from datetime import UTC, datetime
import faulthandler
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from typing import TextIO

from agent_runtime.common.secrets import RedactingLoggingFilter, install_log_redaction
from agent_runtime.daemon.paths import logs_dir_path

_FAULT_LOG_HANDLE: TextIO | None = None
MAX_LOG_FILES_TO_KEEP: int = 10


def _prune_old_logs(log_dir: Path) -> None:
    for pattern in ("daemon_*.log*", "faulthandler_*.log"):
        files = sorted(
            log_dir.glob(pattern),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        for old_file in files[MAX_LOG_FILES_TO_KEEP:]:
            try:
                old_file.unlink()
            except OSError:
                pass


def setup_daemon_logging(runtime_home: Path, level: int = logging.INFO) -> Path:
    global _FAULT_LOG_HANDLE

    log_dir = logs_dir_path(runtime_home)
    _prune_old_logs(log_dir)

    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    pid = os.getpid()

    log_path = log_dir / f"daemon_{ts_str}_{pid}.log"
    fault_path = log_dir / f"faulthandler_{ts_str}_{pid}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(RedactingLoggingFilter())

    root_logger.addHandler(file_handler)
    install_log_redaction(root_logger)

    try:
        if _FAULT_LOG_HANDLE is not None and not _FAULT_LOG_HANDLE.closed:
            _FAULT_LOG_HANDLE.close()
        _FAULT_LOG_HANDLE = open(fault_path, "a", encoding="utf-8")
        faulthandler.enable(file=_FAULT_LOG_HANDLE, all_threads=True)
    except Exception:
        pass

    return log_path


def close_daemon_logging() -> None:
    global _FAULT_LOG_HANDLE
    try:
        if faulthandler.is_enabled():
            faulthandler.disable()
    except Exception:
        pass

    if _FAULT_LOG_HANDLE is not None:
        try:
            _FAULT_LOG_HANDLE.close()
        except Exception:
            pass
        _FAULT_LOG_HANDLE = None

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        if isinstance(handler, logging.FileHandler):
            try:
                handler.flush()
                handler.close()
            except Exception:
                pass
            root_logger.removeHandler(handler)