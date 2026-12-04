import asyncio
from collections.abc import Callable
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import psutil
import uvicorn

from agent_runtime.common.clock import Clock, SystemClock
from agent_runtime.common.secrets import KeyringSecretStore, SecretStore
from agent_runtime.daemon.app import create_control_app
from agent_runtime.daemon.auth import ClientTokenManager
from agent_runtime.daemon.discovery import (
    ControlInfo,
    is_daemon_process_alive,
    read_control_file,
    remove_control_file,
    write_control_file_atomic,
)
from agent_runtime.daemon.lock import DaemonAlreadyRunningError, DaemonLock
from agent_runtime.daemon.logging_setup import close_daemon_logging, setup_daemon_logging
from agent_runtime.daemon.paths import mcp_recipes_path, resolve_runtime_home
from agent_runtime.daemon.socket_bind import create_exclusive_loopback_socket
from agent_runtime.engine.config import EngineConfig
from agent_runtime.engine.engine import Engine
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.mcp.job_object import init_runtime_job_object
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.mcp.recipes import load_mcp_recipes_file
from agent_runtime.storage.database import Storage, open_storage
from agent_runtime.validation.schema_resolver import SchemaResolver

logger = logging.getLogger(__name__)


class _EmbeddedUvicornServer(uvicorn.Server):
    """Uvicorn server without signal handler installation for embedded/test use."""

    def install_signal_handlers(self) -> None:
        pass


class DaemonServer:
    def __init__(
        self,
        runtime_home: Path | str | None = None,
        *,
        is_daemon_process: bool = False,
        llm_adapter: LLMAdapter | None = None,
        secret_store: SecretStore | None = None,
        schema_resolver: SchemaResolver | None = None,
        engine_config: EngineConfig | None = None,
        clock: Clock | None = None,
        app_factory: Callable[["DaemonServer"], Any] | None = None,
        lock_timeout: float = 5.0,
    ) -> None:
        self.runtime_home = resolve_runtime_home(runtime_home)
        self.is_daemon_process = is_daemon_process
        self.llm_adapter = llm_adapter
        self.secret_store = secret_store or KeyringSecretStore()
        self.schema_resolver = schema_resolver
        self.engine_config = engine_config or EngineConfig()
        self.clock = clock or SystemClock()
        self.app_factory = app_factory or create_control_app
        self.lock_timeout = lock_timeout

        self.lock = DaemonLock(self.runtime_home)
        self.log_path: Path | None = None
        self.storage: Storage | None = None
        self.token_manager: ClientTokenManager | None = None
        self.mcp_manager: McpSessionManager | None = None
        self.engine: Engine | None = None
        self.control_info: ControlInfo | None = None

        self._sock: socket.socket | None = None
        self._uvicorn_server: uvicorn.Server | None = None
        self._shutdown_event = asyncio.Event()
        self._drain_timeout: float = 2.0
        self._force_timeout: float = 5.0

    @property
    def is_shutting_down(self) -> bool:
        return self._shutdown_event.is_set()

    def request_shutdown(self, drain_timeout: float = 2.0, force_timeout: float = 5.0) -> None:
        self._drain_timeout = drain_timeout
        self._force_timeout = force_timeout
        self._shutdown_event.set()
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True

    async def serve(self) -> None:
        self.lock.acquire(timeout=self.lock_timeout)

        try:
            if self.is_daemon_process:
                init_runtime_job_object()

            self.log_path = setup_daemon_logging(self.runtime_home)
            logger.info("Daemon starting in runtime_home='%s' (PID=%s)", self.runtime_home, os.getpid())

            async with open_storage(self.runtime_home, self.clock) as storage:
                self.storage = storage

                self.token_manager = ClientTokenManager(storage, self.runtime_home, self.clock)
                await self.token_manager.ensure_default_client("default")

                recipes_file = mcp_recipes_path(self.runtime_home)
                recipes_res = load_mcp_recipes_file(recipes_file)
                self.mcp_manager = McpSessionManager(
                    recipes=recipes_res.recipes,
                    storage=storage,
                    secret_store=self.secret_store,
                    storage_home=self.runtime_home,
                    recipes_file_path=recipes_file,
                )

                self.engine = Engine(
                    storage=storage,
                    llm_adapter=self.llm_adapter,
                    mcp_manager=self.mcp_manager,
                    secret_store=self.secret_store,
                    schema_resolver=self.schema_resolver,
                    config=self.engine_config,
                    clock=self.clock,
                    storage_home=self.runtime_home,
                )

                await self.engine.startup()

                sock, bound_port = create_exclusive_loopback_socket("127.0.0.1", 0)
                self._sock = sock

                proc = psutil.Process(os.getpid())
                self.control_info = ControlInfo(
                    pid=proc.pid,
                    create_time=proc.create_time(),
                    host="127.0.0.1",
                    port=bound_port,
                    started_at=self.clock.now(),
                )
                write_control_file_atomic(self.runtime_home, self.control_info)
                logger.info("Daemon listening on http://127.0.0.1:%s", bound_port)

                try:
                    if self.app_factory is not None:
                        app = self.app_factory(self)
                        uv_config = uvicorn.Config(
                            app=app,
                            host="127.0.0.1",
                            port=bound_port,
                            log_config=None,
                            access_log=False,
                            timeout_graceful_shutdown=2,
                        )
                        server_cls = uvicorn.Server if self.is_daemon_process else _EmbeddedUvicornServer
                        self._uvicorn_server = server_cls(uv_config)
                        await self._uvicorn_server.serve(sockets=[sock])
                    else:
                        await self._shutdown_event.wait()
                finally:
                    logger.info("Daemon shutting down (drain_timeout=%s)...", self._drain_timeout)
                    await self.engine.shutdown(
                        drain_timeout=self._drain_timeout,
                        force_timeout=self._force_timeout,
                    )
                    remove_control_file(self.runtime_home)
                    if self._sock is not None:
                        try:
                            self._sock.close()
                        except OSError:
                            pass
                        self._sock = None
        except Exception as exc:
            logger.error("Daemon server failed: %s", exc, exc_info=True)
            raise
        finally:
            remove_control_file(self.runtime_home)
            close_daemon_logging()
            self.lock.release()


def run_daemon_process(runtime_home: Path | str | None = None) -> int:
    server = DaemonServer(runtime_home=runtime_home, is_daemon_process=True)
    try:
        asyncio.run(server.serve())
        return 0
    except DaemonAlreadyRunningError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0


def spawn_daemon_background(
    runtime_home: Path | str | None = None,
    *,
    startup_timeout: float = 15.0,
) -> ControlInfo:
    from agent_runtime.daemon.paths import logs_dir_path

    home = resolve_runtime_home(runtime_home)
    existing = read_control_file(home)
    if existing is not None and is_daemon_process_alive(existing):
        raise DaemonAlreadyRunningError(home / "daemon.lock", existing)

    env = dict(os.environ)
    env["AGENT_RUNTIME_HOME"] = str(home)
    env["PYTHONUTF8"] = "1"

    creationflags = (
        subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        if sys.platform == "win32"
        else 0
    )

    boot_log_path = logs_dir_path(home) / "daemon-boot.log"
    boot_log_file = open(boot_log_path, "a", encoding="utf-8")
    try:
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": boot_log_file,
            "stderr": boot_log_file,
            "env": env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = creationflags
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, "-m", "agent_runtime.daemon", "--runtime-home", str(home)],
            **popen_kwargs,
        )
    finally:
        boot_log_file.close()

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            if rc == 2:
                info = read_control_file(home)
                raise DaemonAlreadyRunningError(home / "daemon.lock", info)
            boot_tail = ""
            if boot_log_path.exists():
                boot_tail = boot_log_path.read_text(encoding="utf-8", errors="replace")[-500:]
            raise RuntimeError(f"Daemon process exited prematurely with code {rc}. Boot log:\n{boot_tail}")

        info = read_control_file(home)
        if info is not None and is_daemon_process_alive(info):
            proc._child_created = False  # type: ignore[attr-defined]
            return info

        time.sleep(0.05)

    proc.kill()
    proc.wait()
    raise TimeoutError(f"Timed out waiting for daemon to write control.json in '{home}'")