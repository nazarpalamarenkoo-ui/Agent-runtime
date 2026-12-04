import asyncio
import logging
from pathlib import Path
import psutil

from agent_runtime.common.ids import RunId
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.events import EventDraft, EventType
from agent_runtime.mcp.process_registry import register_mcp_process, unregister_mcp_process
from agent_runtime.mcp.recipes import ResolvedRecipe, load_mcp_recipes_file
from agent_runtime.mcp.session import McpSession, SessionState
from agent_runtime.security.contracts import PathJailViolation
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events

logger = logging.getLogger(__name__)


def validate_workspace_directory_safety(workspace_dir: Path | None, storage_home: Path | None = None) -> None:
    """Ensures workspace is not a drive root, home directory, or runtime_home."""
    if workspace_dir is None:
        return

    ws = workspace_dir.resolve()

    if ws.parent == ws or len(ws.parts) <= 1:
        raise PathJailViolation(f"Workspace directory cannot be the root of a drive: '{ws}'")

    try:
        user_home = Path.home().resolve()
        if ws == user_home:
            raise PathJailViolation(f"Workspace directory cannot be the user home directory: '{ws}'")
    except (RuntimeError, ValueError):
        pass

    if storage_home is not None:
        sh = storage_home.resolve()
        if ws == sh:
            raise PathJailViolation(f"Workspace directory cannot be identical to runtime_home: '{ws}'")
        try:
            if sh.is_relative_to(ws):
                raise PathJailViolation(f"runtime_home ('{sh}') cannot reside inside workspace directory ('{ws}')")
        except ValueError:
            pass


class McpSessionManager:
    def __init__(
        self,
        recipes: dict[str, ResolvedRecipe],
        storage: Storage,
        secret_store: SecretStore | None = None,
        workspace_dir: Path | None = None,
        storage_home: Path | None = None,
        recipes_file_path: Path | None = None,
    ) -> None:
        validate_workspace_directory_safety(workspace_dir, storage_home)

        self.recipes = dict(recipes)
        self.storage = storage
        self.secret_store = secret_store
        self.workspace_dir = workspace_dir
        self.storage_home = storage_home
        self.recipes_file_path = recipes_file_path

        self._sessions: dict[tuple[RunId, str], McpSession] = {}
        self._locks: dict[tuple[RunId, str], asyncio.Lock] = {}
        self._manager_lock = asyncio.Lock()

    async def reload_recipes(self) -> dict[str, ResolvedRecipe]:
        """Reloads MCP recipes strictly from runtime_home/mcp_servers.json."""
        async with self._manager_lock:
            target_path = self.recipes_file_path
            if target_path is not None and target_path.exists():
                load_res = load_mcp_recipes_file(target_path, workspace_dir=self.workspace_dir)
                if not load_res.ok:
                    msgs = "; ".join(i.message for i in load_res.report.errors)
                    raise ValueError(f"Failed reloading MCP recipes from '{target_path}': {msgs}")
                self.recipes = dict(load_res.recipes)
            elif target_path is not None and not target_path.exists():
                self.recipes = {}
            return dict(self.recipes)

    async def get_or_create_session(
        self,
        run_id: RunId,
        tool_slug: str,
        *,
        workspace_dir: Path | None = None,
    ) -> McpSession:
        key = (run_id, tool_slug)
        effective_workspace = workspace_dir if workspace_dir is not None else self.workspace_dir
        validate_workspace_directory_safety(effective_workspace, self.storage_home)

        async with self._manager_lock:
            if key not in self._locks:
                self._locks[key] = asyncio.Lock()
            session_lock = self._locks[key]
            resolved = self.recipes.get(tool_slug)

        async with session_lock:
            existing = self._sessions.get(key)
            if existing and existing.state == SessionState.ready and existing.is_alive():
                return existing

            if existing is not None:
                await self._close_session(existing)
                self._sessions.pop(key, None)

            if not resolved:
                raise ValueError(f"No configured recipe for MCP server '{tool_slug}'")

            session = McpSession(
                resolved=resolved,
                secret_store=self.secret_store,
                workspace_dir=effective_workspace,
            )

            await session.start()
            self._sessions[key] = session

            if session.pid and session.create_time:
                try:
                    await register_mcp_process(
                        self.storage, session.pid, session.create_time, tool_slug, run_id
                    )
                except Exception as exc:
                    logger.warning("Failed to register MCP process %s in registry: %s", session.pid, exc)

            now = self.storage.clock.now()
            try:
                await self.storage.write(
                    lambda tx: events.insert_event(
                        tx.conn,
                        EventDraft(
                            type=EventType.mcp_connected,
                            run_id=run_id,
                            data={
                                "slug": tool_slug,
                                "pid": session.pid,
                                "create_time": session.create_time,
                                "executable": str(resolved.resolved_executable),
                                "version": resolved.recipe.version,
                            },
                        ),
                        now,
                    )
                )
            except Exception as exc:
                logger.warning("Could not persist mcp.connected event: %s", exc)

            return session

    async def _close_session(self, session: McpSession) -> None:
        pid = session.pid
        create_time = session.create_time
        try:
            await session.close()
        finally:
            if pid and create_time:
                try:
                    await unregister_mcp_process(self.storage, pid, create_time)
                except Exception as exc:
                    logger.warning("Failed to unregister process %s: %s", pid, exc)

    async def close_run_sessions(self, run_id: RunId) -> None:
        async with self._manager_lock:
            to_close = [k for k in self._sessions.keys() if k[0] == run_id]
            sessions = [self._sessions.pop(k) for k in to_close]
            for k in to_close:
                self._locks.pop(k, None)

        if sessions:
            await asyncio.gather(*(self._close_session(s) for s in sessions), return_exceptions=True)

    async def close_all(self, timeout: float = 5.0) -> None:
        async with self._manager_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._locks.clear()

        if sessions:
            try:
                async with asyncio.timeout(timeout):
                    await asyncio.gather(*(self._close_session(s) for s in sessions), return_exceptions=True)
            except TimeoutError:
                logger.warning("MCP close_all timed out; force killing remaining sessions")
                for s in sessions:
                    if s.pid and s.create_time:
                        try:
                            p = psutil.Process(s.pid)
                            if abs(p.create_time() - s.create_time) < 1.0:
                                descendants = p.children(recursive=True)
                                for child in descendants:
                                    try:
                                        child.kill()
                                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                                        pass
                                p.kill()
                        except Exception:
                            pass

                        try:
                            await unregister_mcp_process(self.storage, s.pid, s.create_time)
                        except Exception:
                            pass