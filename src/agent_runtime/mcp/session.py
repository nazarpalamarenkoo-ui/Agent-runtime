import asyncio
from enum import StrEnum
import io
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, TextIO, cast
import uuid

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import psutil

from agent_runtime.common.redaction import redact_sensitive_text
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.mcp.contracts import McpRecipe, WorkingDirKind
from agent_runtime.mcp.job_object import WindowsJobObject
from agent_runtime.mcp.recipes import ResolvedRecipe

logger = logging.getLogger(__name__)

_SPAWN_LOCK: asyncio.Lock | None = None
_SPAWN_LOCK_LOOP: asyncio.AbstractEventLoop | None = None


def _get_spawn_lock() -> asyncio.Lock:
    global _SPAWN_LOCK, _SPAWN_LOCK_LOOP
    loop = asyncio.get_running_loop()
    if _SPAWN_LOCK is None or _SPAWN_LOCK_LOOP is not loop:
        _SPAWN_LOCK = asyncio.Lock()
        _SPAWN_LOCK_LOOP = loop
    return _SPAWN_LOCK


class McpSessionError(Exception):
    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.message)
        self.error = error


class McpTransportError(Exception):
    """An error caused by a communication channel disruption or an abnormal termination of the server process."""


def unwrap_mcp_exception(exc: BaseException) -> BaseException:
    if isinstance(exc, BaseExceptionGroup):
        return unwrap_mcp_exception(exc.exceptions[0])
    return exc


def build_isolated_environment(
    recipe: McpRecipe,
    secret_store: SecretStore | None = None,
    session_marker: str | None = None,
    workspace_dir: Path | None = None,
) -> dict[str, str]:
    env: dict[str, str] = {"PYTHONUTF8": "1"}

    if session_marker:
        env["__MCP_SESSION_MARKER"] = session_marker

    if workspace_dir:
        env["MCP_WORKSPACE_ROOT"] = str(workspace_dir.resolve())

    if sys.platform == "win32":
        for var in (
            "SystemRoot",
            "PATH",
            "TEMP",
            "TMP",
            "COMSPEC",
            "PATHEXT",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
        ):
            if var in os.environ:
                env[var] = os.environ[var]
    else:
        for var in ("PATH", "HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
            if var in os.environ:
                env[var] = os.environ[var]

    for env_var, cred_ref in recipe.env.items():
        if secret_store is None:
            raise McpSessionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"SecretStore is required to resolve MCP secret '{cred_ref}' for env '{env_var}'",
                )
            )
        secret_entry = secret_store.get_secret(cred_ref)
        if secret_entry is None:
            raise McpSessionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"Secret reference '{cred_ref}' required by MCP server '{recipe.slug}' not found in store",
                )
            )
        env[env_var] = secret_entry.secret.get_secret_value()

    return env


class SessionState(StrEnum):
    starting = "starting"
    ready = "ready"
    unhealthy = "unhealthy"
    stopping = "stopping"
    stopped = "stopped"


class StderrFileBuffer(io.TextIOBase):
    def __init__(self, max_bytes: int = 16 * 1024, temp_dir: Path | None = None) -> None:
        super().__init__()
        self.max_bytes = max_bytes
        if temp_dir:
            temp_dir.mkdir(parents=True, exist_ok=True)
        self._temp_file = tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=temp_dir,
            delete=False,
            prefix="mcp_stderr_",
            suffix=".log",
        )
        self.path = Path(self._temp_file.name)

    @property
    def file(self) -> TextIO:
        return cast(TextIO, self._temp_file)

    def fileno(self) -> int:
        return self._temp_file.fileno()

    def get_output(self) -> str:
        try:
            self._temp_file.flush()
            size = self.path.stat().st_size
            offset = max(0, size - self.max_bytes)
            with self.path.open("rb") as f:
                if offset > 0:
                    f.seek(offset)
                raw = f.read(self.max_bytes)
            text = raw.decode("utf-8", errors="replace")
            return str(redact_sensitive_text(text))
        except Exception:
            return ""

    def close(self) -> None:
        try:
            if not self._temp_file.closed:
                self._temp_file.close()
        except Exception:
            pass
        try:
            if self.path.exists():
                self.path.unlink()
        except Exception:
            pass


class McpSession:
    def __init__(
        self,
        resolved: ResolvedRecipe,
        *,
        secret_store: SecretStore | None = None,
        workspace_dir: Path | None = None,
        temp_dir: Path | None = None,
    ) -> None:
        self.resolved = resolved
        self.recipe = resolved.recipe
        self.secret_store = secret_store
        self.workspace_dir = workspace_dir
        self.session_marker = uuid.uuid4().hex

        if self.recipe.working_dir == WorkingDirKind.workspace and self.workspace_dir is None:
            raise McpSessionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"MCP recipe '{self.recipe.slug}' requires workspace working_dir, but workspace_dir was not provided.",
                )
            )

        self.state = SessionState.starting
        self.pid: int | None = None
        self.create_time: float | None = None
        self.stderr_buffer = StderrFileBuffer(temp_dir=temp_dir)

        self._session: ClientSession | None = None
        self._ready_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._start_error: BaseException | None = None
        self._actor_task: asyncio.Task[None] | None = None
        self._semaphore = asyncio.Semaphore(self.recipe.max_concurrent_calls)
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._close_lock = asyncio.Lock()
        self._job_object: WindowsJobObject | None = None

    def is_alive(self) -> bool:
        """Checks whether the underlying OS process is still running."""
        if self.state != SessionState.ready or self._session is None:
            return False
        if self.pid is not None and self.create_time is not None:
            try:
                p = psutil.Process(self.pid)
                return p.is_running() and abs(p.create_time() - self.create_time) < 1.0
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return False
        return True

    async def start(self) -> None:
        if self.state != SessionState.starting:
            return

        self._actor_task = asyncio.create_task(self._lifecycle_actor())

        try:
            async with asyncio.timeout(float(self.recipe.startup_timeout_seconds)):
                await self._ready_event.wait()
        except TimeoutError:
            self.state = SessionState.unhealthy
            await self.close()
            raise McpSessionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"MCP server '{self.recipe.slug}' startup timed out after {self.recipe.startup_timeout_seconds}s",
                )
            )

        if self._start_error is not None:
            self.state = SessionState.unhealthy
            err_details = str(self._start_error)
            stderr_tail = self.stderr_buffer.get_output()
            if stderr_tail:
                err_details = f"{err_details}\nServer stderr:\n{stderr_tail}"
            await self.close()
            raise McpSessionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"MCP server '{self.recipe.slug}' failed to initialize: {err_details}",
                )
            )

    async def _lifecycle_actor(self) -> None:
        try:
            env = build_isolated_environment(
                self.recipe, self.secret_store, self.session_marker, self.workspace_dir
            )
        except Exception as e:
            self._start_error = e
            self.state = SessionState.unhealthy
            self._ready_event.set()
            return

        if self.recipe.working_dir == WorkingDirKind.workspace and self.workspace_dir is not None:
            self.workspace_dir.mkdir(parents=True, exist_ok=True)
        cwd = str(self.workspace_dir) if self.recipe.working_dir == WorkingDirKind.workspace and self.workspace_dir else None

        server_params = StdioServerParameters(
            command=str(self.resolved.resolved_executable),
            args=list(self.recipe.args),
            env=env,
            cwd=cwd,
        )

        spawn_lock = _get_spawn_lock()
        await spawn_lock.acquire()
        stdio_cm = stdio_client(server_params, errlog=self.stderr_buffer.file)
        entered_stdio = False

        try:
            before_children = {p.pid for p in psutil.Process().children(recursive=False)}
            t_spawn = time.time()
            read_stream, write_stream = await stdio_cm.__aenter__()
            entered_stdio = True

            t_deadline = time.time() + 0.5
            while time.time() < t_deadline and self.pid is None:
                current_children = psutil.Process().children(recursive=False)
                for child in current_children:
                    if child.pid not in before_children and child.create_time() >= t_spawn - 1.0:
                        self.pid = child.pid
                        self.create_time = child.create_time()
                        break
                if self.pid is None:
                    # Non-blocking sleep in event loop
                    await asyncio.sleep(0.05)

            if sys.platform == "win32" and self.pid is not None:
                try:
                    self._job_object = WindowsJobObject()
                    if not self._job_object.assign_process(self.pid):
                        logger.warning("Failed to assign pid %s to Job Object", self.pid)
                    # Attach all child processes (e.g., python spawned by venv launcher)
                    p = psutil.Process(self.pid)
                    for child in p.children(recursive=True):
                        self._job_object.assign_process(child.pid)
                except Exception as jo_err:
                    logger.warning("Could not attach Windows Job Object to pid %s: %s", self.pid, jo_err)

        except BaseException as spawn_err:
            # Detect spawn failure quickly without waiting for startup_timeout
            self._start_error = unwrap_mcp_exception(spawn_err)
            self.state = SessionState.unhealthy
            self._ready_event.set()
            return
        finally:
            spawn_lock.release()

        try:
            async with ClientSession(read_stream=read_stream, write_stream=write_stream) as session:
                await session.initialize()
                self._session = session
                self.state = SessionState.ready
                self._ready_event.set()

                await self._stop_event.wait()
        except BaseException as exc:
            self._start_error = unwrap_mcp_exception(exc)
            self.state = SessionState.unhealthy
            self._ready_event.set()
        finally:
            self.state = SessionState.stopped
            self._session = None
            if entered_stdio:
                try:
                    await stdio_cm.__aexit__(*sys.exc_info())
                except BaseException:
                    pass

    async def list_tools(self) -> list[Any]:
        self._ensure_healthy()
        assert self._session is not None
        res = await self._session.list_tools()
        return list(getattr(res, "tools", []))

    async def call_tool(self, operation: str, arguments: dict[str, Any], timeout: float) -> Any:
        self._ensure_healthy()
        assert self._session is not None

        async with self._semaphore:
            try:
                async with asyncio.timeout(timeout):
                    return await self._session.call_tool(operation, arguments=arguments)
            except TimeoutError:
                self.state = SessionState.unhealthy
                self._trigger_background_close()
                raise
            except asyncio.CancelledError:
                self.state = SessionState.unhealthy
                self._trigger_background_close()
                raise
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                self.state = SessionState.unhealthy
                self._trigger_background_close()
                unwrapped = unwrap_mcp_exception(exc)
                raise McpTransportError(f"MCP process communication failed: {unwrapped}") from unwrapped

    def _trigger_background_close(self) -> None:
        task = asyncio.create_task(self.close())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _ensure_healthy(self) -> None:
        if self.state != SessionState.ready or self._session is None or not self.is_alive():
            self.state = SessionState.unhealthy
            raise McpSessionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"MCP session '{self.recipe.slug}' is not ready or process died in idle (state: {self.state})",
                )
            )

    async def close(self) -> None:
        async with self._close_lock:
            if self.state in (SessionState.stopping, SessionState.stopped):
                return

            self.state = SessionState.stopping
            self._stop_event.set()

            if self._actor_task and not self._actor_task.done():
                try:
                    async with asyncio.timeout(float(self.recipe.shutdown_timeout_seconds)):
                        await self._actor_task
                except (TimeoutError, asyncio.CancelledError):
                    self._actor_task.cancel()
                    if self.pid and self.create_time:
                        try:
                            p = psutil.Process(self.pid)
                            if abs(p.create_time() - self.create_time) < 1.0:
                                descendants = p.children(recursive=True)
                                for child in descendants:
                                    try:
                                        child.kill()
                                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                                        pass
                                p.kill()
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass

            if self._job_object:
                try:
                    self._job_object.close()
                except Exception:
                    pass
                self._job_object = None

            self.state = SessionState.stopped
            self.stderr_buffer.close()