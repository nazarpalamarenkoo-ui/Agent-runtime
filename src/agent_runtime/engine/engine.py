import asyncio
import inspect
import json
import logging
from pathlib import Path
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from agent_runtime.common.clock import Clock, Sleeper, SystemClock, SystemSleeper
from agent_runtime.common.ids import IdGenerator, RunId, UuidIdGenerator
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import JsonData, SpecId
from agent_runtime.contracts.events import Actor, Event, EventDraft, EventType
from agent_runtime.contracts.pipeline import (
    PipelineSpec,
    canonical_json,
    compute_spec_hash,
)
from agent_runtime.contracts.runtime import NodeExecution, NodeKey, Run, RunDetail
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
    is_terminal_run_status,
)
from agent_runtime.contracts.tool_calls import ToolCallRecord, ToolEffect
from agent_runtime.engine.config import EngineConfig
from agent_runtime.engine.executors.factory import AdapterFactory, build_caching_adapter_factory
from agent_runtime.engine.preflight import preflight_check
from agent_runtime.engine.runner import RunnerStateError, RunRunner
from agent_runtime.engine.termination import cancel_non_terminal_nodes
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.mcp.manager import McpSessionManager, validate_workspace_directory_safety
from agent_runtime.mcp.process_registry import cleanup_orphan_mcp_processes
from agent_runtime.mcp.recipes import ResolvedRecipe
from agent_runtime.recovery.reconcile import (
    ReconciliationReport,
    reconcile_on_startup,
)
from agent_runtime.recovery.reevaluate import reevaluate_run
from agent_runtime.security.contracts import UnsupportedPlatformError
from agent_runtime.state_machine.errors import IntentOpen, InvalidTransition, StateMachineError
from agent_runtime.storage.database import Storage
from agent_runtime.storage.errors import ConcurrentModification, NotFound
from agent_runtime.storage.repositories import events, nodes, payloads as payloads_repo, runs, tool_calls
from agent_runtime.storage.repositories import memory as memory_repo
from agent_runtime.storage.transitions import (
    apply_node_transition,
    apply_run_transition,
    create_run,
)
from agent_runtime.validation.issues import ValidationReport, format_path
from agent_runtime.validation.pipeline_validator import validate_pipeline
from agent_runtime.validation.schema_resolver import (
    SchemaResolver,
    SnapshotSchemaResolver,
    extract_pipeline_schemas,
)

logger = logging.getLogger(__name__)

ResolveAction = Literal["retry", "skip", "completed"]


class EngineError(Exception):
    """Base exception for engine errors."""


class PipelineValidationError(EngineError):
    def __init__(self, report: ValidationReport) -> None:
        err_messages = [f"{format_path(i.path)}: {i.message}" for i in report.errors]
        super().__init__("Pipeline validation failed:\n" + "\n".join(err_messages))
        self.report = report


class SchemaResolverRequiredError(EngineError):
    """Raised when pipeline defines output_schema on nodes but no schema_resolver was provided."""


class MaxActiveRunsExceeded(EngineError):
    """Raised when starting a new Run would exceed config.max_active_runs."""

    def __init__(self, active_count: int, max_active_runs: int) -> None:
        super().__init__(
            f"Maximum active runs limit reached ({active_count}/{max_active_runs}). "
            "Wait for an active run to finish or cancel an existing run."
        )
        self.active_count = active_count
        self.max_active_runs = max_active_runs


class StateConflictError(EngineError):
    """Raised when a requested transition or resolution conflicts with current state (maps to HTTP 409)."""

    def __init__(self, message: str, *, current_status: str | None = None) -> None:
        super().__init__(message)
        self.current_status = current_status


class RunAlreadyActive(StateConflictError):
    """Raised when attempting to start or resume a Run that is already executing in this engine."""


def _expand_generic_read_ops_in_spec(
    spec: PipelineSpec,
    mcp_manager: McpSessionManager | None,
) -> PipelineSpec:
    if mcp_manager is None or not mcp_manager.recipes:
        return spec

    changed = False
    new_agents = []
    for ag in spec.agents:
        new_allowed = []
        ag_changed = False
        for at in ag.allowed_tools:
            res_rec = mcp_manager.recipes.get(at.tool)
            if (
                res_rec is not None
                and at.operations == ("read",)
                and "read" not in res_rec.recipe.operations
            ):
                read_ops = tuple(
                    op for op, eff in res_rec.recipe.operations.items()
                    if eff == ToolEffect.read
                )
                if read_ops:
                    new_allowed.append(AllowedTool(tool=at.tool, operations=read_ops))
                    ag_changed = True
                    continue
            new_allowed.append(at)
        if ag_changed:
            changed = True
            new_agents.append(ag.model_copy(update={"allowed_tools": tuple(new_allowed)}))
        else:
            new_agents.append(ag)

    return spec.model_copy(update={"agents": tuple(new_agents)}) if changed else spec


def _repair_stale_tool_operations_json(
    spec_json: str,
    mcp_manager: McpSessionManager | None,
) -> str | None:
    if mcp_manager is None or not mcp_manager.recipes:
        return None
    try:
        data = json.loads(spec_json)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    changed = False
    for ag in data.get("agents") or []:
        if not isinstance(ag, dict):
            continue
        for at in ag.get("allowed_tools") or []:
            if not isinstance(at, dict):
                continue
            tool_slug = at.get("tool")
            ops = at.get("operations")
            res_rec = mcp_manager.recipes.get(tool_slug) if isinstance(tool_slug, str) else None
            if (
                res_rec is not None
                and ops == ["read"]
                and "read" not in res_rec.recipe.operations
            ):
                read_ops = [
                    op for op, eff in res_rec.recipe.operations.items()
                    if eff == ToolEffect.read
                ]
                if read_ops:
                    at["operations"] = read_ops
                    changed = True

    if not changed:
        return None
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Engine:
    """Public runtime engine for executing pipelines in Engine v0."""

    def __init__(
        self,
        storage: Storage,
        *,
        llm_adapter: LLMAdapter | Mapping[str, LLMAdapter] | AdapterFactory | None = None,
        mcp_manager: McpSessionManager | None = None,
        secret_store: SecretStore | None = None,
        schema_resolver: SchemaResolver | None = None,
        config: EngineConfig | None = None,
        clock: Clock | None = None,
        sleeper: Sleeper | None = None,
        id_generator: IdGenerator | None = None,
        storage_home: Path | None = None,
    ) -> None:
        self.storage = storage
        self.mcp_manager = mcp_manager
        self.secret_store = secret_store
        self.schema_resolver = schema_resolver
        self.config = config or EngineConfig()
        self.clock = clock or SystemClock()
        self.sleeper = sleeper or SystemSleeper()
        self.id_generator = id_generator or UuidIdGenerator()
        self.storage_home = storage_home or (mcp_manager.storage_home if mcp_manager else None)

        self.adapter_factory = build_caching_adapter_factory(
            llm_adapter,
            secret_store,
            max_concurrent_per_credential=self.config.max_concurrent_llm_calls_per_credential,
        )
        self.llm_adapter = llm_adapter

        self._runners: dict[RunId, RunRunner] = {}
        self._tasks: dict[RunId, asyncio.Task[Run]] = {}
        self._active_runs: set[RunId] = set()
        self._runs_started_count: int = 0
        self._shutting_down = False

    def _ensure_schema_resolver(
        self,
        spec: PipelineSpec,
        resolver: SchemaResolver | None = None,
    ) -> None:
        effective = resolver or self.schema_resolver
        has_schemas = any(getattr(n, "output_schema", None) is not None for n in spec.nodes)
        if has_schemas and effective is None:
            raise SchemaResolverRequiredError(
                "Pipeline contains nodes declaring 'output_schema', but no 'schema_resolver' "
                "was provided to Engine. Pass a SchemaResolver instance to validate schemas."
            )

    async def startup(self) -> ReconciliationReport:
        report = await self.recover_all()

        running_runs = await self.storage.read(
            lambda conn: runs.list_runs_by_status(conn, [RunStatus.running])
        )
        for r in running_runs:
            if r.run_id not in self._active_runs:
                await self.resume_run(r.run_id, wait=False, _bypass_limit=True)

        return report

    async def retry_failed_run(self, run_id: RunId) -> RunDetail:
        """Resumes a stopped, failed, or stuck run from the node where it stopped."""
        existing_task = self._tasks.get(run_id)
        if existing_task is not None and not existing_task.done():
            await asyncio.gather(existing_task, return_exceptions=True)
        self._active_runs.discard(run_id)

        if self.mcp_manager is not None:
            await self.mcp_manager.reload_recipes()

        mcp_mgr = self.mcp_manager

        def _reset_failed_nodes(tx) -> None:
            r = runs.get_run(tx.conn, run_id)
            if r is None:
                raise NotFound(f"Run '{run_id}' not found")
            spec_json = runs.get_spec_snapshot(tx.conn, r.spec_hash)
            if spec_json:
                repaired = _repair_stale_tool_operations_json(spec_json, mcp_mgr)
                if repaired is not None:
                    runs.update_spec_snapshot_json(tx.conn, r.spec_hash, repaired)
            runs.reset_run_for_retry(tx.conn, run_id)

        await self.storage.write(_reset_failed_nodes)
        await self.resume_run(run_id, wait=False, _bypass_limit=True)
        return await self.get_run_detail(run_id)

    async def start_run(
        self,
        spec: PipelineSpec,
        run_input: JsonData = None,
        *,
        run_id: RunId | None = None,
        workspace: Path | str | None = None,
        schemas: Mapping[str, Mapping[str, Any]] | None = None,
        pinned: bool = False,
        wait: bool = True,
    ) -> Run:
        if self._shutting_down:
            raise EngineError("Engine is shutting down; new runs are rejected.")

        if len(self._active_runs) >= self.config.max_active_runs:
            raise MaxActiveRunsExceeded(len(self._active_runs), self.config.max_active_runs)

        ws_path: Path | None = None
        if workspace is not None:
            ws_path = Path(workspace).resolve()
            validate_workspace_directory_safety(ws_path, self.storage_home)
        elif self.mcp_manager is not None and self.mcp_manager.workspace_dir is not None:
            ws_path = self.mcp_manager.workspace_dir.resolve()

        run_resolver: SchemaResolver | None = self.schema_resolver
        if schemas:
            run_resolver = SnapshotSchemaResolver(schemas, fallback=self.schema_resolver)

        self._ensure_schema_resolver(spec, resolver=run_resolver)

        report = validate_pipeline(spec, run_resolver)
        if not report.ok:
            raise PipelineValidationError(report)

        if self.mcp_manager is not None:
            await self.mcp_manager.reload_recipes()
            spec = _expand_generic_read_ops_in_spec(spec, self.mcp_manager)

        recipe_map = (
            {k: v.recipe for k, v in self.mcp_manager.recipes.items()}
            if self.mcp_manager is not None
            else None
        )
        preflight_check(
            spec,
            mcp_recipes=recipe_map,
            secret_store=self.secret_store,
            has_custom_adapter=self.llm_adapter is not None,
            workspace_dir=ws_path,
            storage_home=self.storage_home,
        )

        effective_run_id = run_id or self.id_generator.run_id()
        if effective_run_id in self._active_runs:
            raise RunAlreadyActive(
                f"Run '{effective_run_id}' is already actively executing.",
                current_status=RunStatus.running.value,
            )

        schemas_snapshot = extract_pipeline_schemas(spec.nodes, run_resolver)

        self._active_runs.add(effective_run_id)
        self._runs_started_count += 1

        try:
            spec_str = canonical_json(spec)
            spec_hash = compute_spec_hash(spec_str)
            now = self.clock.now()

            run = Run(
                run_id=effective_run_id,
                pipeline_id=spec.pipeline.id,
                spec_hash=spec_hash,
                status=RunStatus.created,
                input=run_input if run_input is not None else {},
                workspace=str(ws_path) if ws_path is not None else None,
                pinned=pinned,
                created_at=now,
            )

            created_run = await create_run(
                self.storage,
                run,
                spec,
                now=now,
                schemas_snapshot=schemas_snapshot,
            )
            return await self._launch_runner(effective_run_id, wait=wait, fallback_run=created_run)
        except BaseException:
            self._active_runs.discard(effective_run_id)
            raise

    async def resume_run(
        self,
        run_id: RunId,
        *,
        wait: bool = True,
        _bypass_limit: bool = False,
    ) -> Run:
        if sys.platform != "win32":
            raise UnsupportedPlatformError("Agent Runtime currently supports only Windows platform (win32)")

        if self._shutting_down:
            raise EngineError("Engine is shutting down; new runs are rejected.")

        if run_id in self._active_runs:
            raise RunAlreadyActive(
                f"Run '{run_id}' is already actively executing.",
                current_status=RunStatus.running.value,
            )

        if not _bypass_limit and len(self._active_runs) >= self.config.max_active_runs:
            raise MaxActiveRunsExceeded(len(self._active_runs), self.config.max_active_runs)

        self._active_runs.add(run_id)
        self._runs_started_count += 1

        try:
            current = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
            if current is None:
                raise NotFound(f"Run '{run_id}' not found")
            if is_terminal_run_status(current.status):
                self._active_runs.discard(run_id)
                return current

            def _load_spec_and_schemas(conn: sqlite3.Connection) -> tuple[str | None, dict[str, dict[str, Any]]]:
                return (
                    runs.get_spec_snapshot(conn, current.spec_hash),
                    runs.get_schemas_snapshot(conn, current.spec_hash),
                )

            spec_json, schemas_dict = await self.storage.read(_load_spec_and_schemas)
            if spec_json:
                spec = PipelineSpec.model_validate_json(spec_json)
                snap_resolver = (
                    SnapshotSchemaResolver(schemas_dict, fallback=self.schema_resolver)
                    if (schemas_dict or self.schema_resolver is not None)
                    else None
                )
                self._ensure_schema_resolver(spec, resolver=snap_resolver)

            return await self._launch_runner(run_id, wait=wait, fallback_run=current)
        except BaseException:
            self._active_runs.discard(run_id)
            raise

    async def _launch_runner(
        self, run_id: RunId, *, wait: bool, fallback_run: Run
    ) -> Run:
        runner = RunRunner(
            run_id=run_id,
            storage=self.storage,
            adapter_factory=self.adapter_factory,
            schema_resolver=self.schema_resolver,
            mcp_manager=self.mcp_manager,
            config=self.config,
            clock=self.clock,
            sleeper=self.sleeper,
            id_generator=self.id_generator,
        )
        self._runners[run_id] = runner

        task = asyncio.create_task(runner.run())
        self._tasks[run_id] = task

        def _cleanup(t: asyncio.Task[Run]) -> None:
            self._active_runs.discard(run_id)
            self._runners.pop(run_id, None)
            self._tasks.pop(run_id, None)

            if not t.cancelled():
                exc = t.exception()
                if exc:
                    if isinstance(exc, RunnerStateError):
                        logger.warning("Run '%s' paused due to state check: %s", run_id, exc)
                    else:
                        logger.error(
                            "Unhandled exception in background Run '%s': %s",
                            run_id,
                            exc,
                            exc_info=exc,
                        )

        task.add_done_callback(_cleanup)

        if wait:
            return await task
        return fallback_run

    async def cancel_run(self, run_id: RunId, *, strict_conflict: bool = False) -> None:
        runner = self._runners.get(run_id)
        if runner:
            runner.request_cancel()
            return

        current_run = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
        if current_run is None:
            raise NotFound(f"Run '{run_id}' not found")
        if is_terminal_run_status(current_run.status):
            if strict_conflict:
                raise StateConflictError(
                    f"Cannot cancel run '{run_id}': already in terminal status '{current_run.status.value}'",
                    current_status=current_run.status.value,
                )
            return

        now = self.clock.now()
        has_indeterminate = await cancel_non_terminal_nodes(self.storage, run_id, Actor.user, now)

        trigger = RunTrigger.approval_requested if has_indeterminate else RunTrigger.cancel_requested
        try:
            await apply_run_transition(
                self.storage,
                run_id,
                trigger,
                Actor.user,
                now=now,
            )
        except (InvalidTransition, ConcurrentModification) as exc:
            latest = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
            status_val = latest.status.value if latest else None
            raise StateConflictError(str(exc), current_status=status_val) from exc

        if self.mcp_manager is not None:
            await self.mcp_manager.close_run_sessions(run_id)

    async def resolve_node(
        self,
        run_id: RunId,
        node_id: SpecId,
        action: ResolveAction,
        *,
        comment: str | None = None,
        output: JsonData = None,
        iteration: int = 1,
        wait: bool = False,
    ) -> RunDetail:
        existing_task = self._tasks.get(run_id)
        if existing_task is not None and not existing_task.done():
            await asyncio.gather(existing_task, return_exceptions=True)
        self._active_runs.discard(run_id)

        current_run = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
        if current_run is None:
            raise NotFound(f"Run '{run_id}' not found")

        key = NodeKey.of(run_id, node_id, iteration)
        current_node = await self.storage.read(lambda conn: nodes.get_node(conn, key))
        if current_node is None:
            raise NotFound(f"Node '{node_id}' (iteration {iteration}) in run '{run_id}' not found")

        trigger_map: dict[ResolveAction, NodeTrigger] = {
            "retry": NodeTrigger.resolve_retry,
            "skip": NodeTrigger.resolve_skip,
            "completed": NodeTrigger.resolve_completed,
        }
        if action not in trigger_map:
            raise ValueError(f"Unsupported resolve action '{action}'. Allowed: retry, skip, completed")

        trigger = trigger_map[action]
        default_out: JsonData = {"resolved_by": "user"}
        effective_output: JsonData = (output if output is not None else default_out) if action == "completed" else None
        now = self.clock.now()

        try:
            await apply_node_transition(
                self.storage,
                key,
                trigger,
                Actor.user,
                now=now,
                output=effective_output,
            )
        except (InvalidTransition, ConcurrentModification, IntentOpen, StateMachineError) as exc:
            latest_node = await self.storage.read(lambda conn: nodes.get_node(conn, key))
            status_str = latest_node.status.value if latest_node else None
            raise StateConflictError(
                f"Conflict resolving node '{node_id}' with action '{action}': {exc}",
                current_status=status_str,
            ) from exc

        await self.storage.write(
            lambda tx: events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.approval_approved,
                    run_id=run_id,
                    node_id=node_id,
                    iteration=iteration,
                    attempt=current_node.attempt,
                    data={
                        "action": action,
                        "actor": Actor.user.value,
                        "comment": comment or "",
                    },
                ),
                now,
            )
        )

        try:
            new_run_status = await reevaluate_run(self.storage, run_id)
        except (InvalidTransition, ConcurrentModification) as exc:
            latest_run = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
            raise StateConflictError(
                str(exc),
                current_status=latest_run.status.value if latest_run else None,
            ) from exc

        if new_run_status == RunStatus.running:
            await self.resume_run(run_id, wait=wait, _bypass_limit=True)

        return await self.get_run_detail(run_id)

    async def approve_run(
        self,
        run_id: RunId,
        *,
        node_id: SpecId | None = None,
        comment: str | None = None,
        feedback: str | None = None,
        modified_args: Mapping[str, Any] | None = None,
        iteration: int = 1,
        wait: bool = False,
    ) -> RunDetail:
        from datetime import timedelta
        from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord

        existing_task = self._tasks.get(run_id)
        if existing_task is not None and not existing_task.done():
            await asyncio.gather(existing_task, return_exceptions=True)
        self._active_runs.discard(run_id)

        current_run = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
        if current_run is None:
            raise NotFound(f"Run '{run_id}' not found")

        run_nodes = await self.storage.read(lambda conn: nodes.list_nodes(conn, run_id))
        target_node: NodeExecution | None = None
        if node_id is not None:
            target_node = next(
                (n for n in run_nodes if n.key.node_id == node_id and n.key.iteration == iteration),
                None,
            )
            if target_node is None:
                raise NotFound(f"Node '{node_id}' in run '{run_id}' not found")
        else:
            target_node = next(
                (n for n in run_nodes if n.status == NodeStatus.waiting_for_approval),
                None,
            )
            if target_node is None:
                raise StateConflictError(
                    f"Run '{run_id}' has no nodes in 'waiting_for_approval' status (run status='{current_run.status.value}')",
                    current_status=current_run.status.value,
                )

        if target_node.status != NodeStatus.waiting_for_approval:
            raise StateConflictError(
                f"Node '{target_node.key.node_id}' is in status '{target_node.status.value}', expected 'waiting_for_approval'",
                current_status=target_node.status.value,
            )

        key = target_node.key
        now = self.clock.now()

        def _find_pending_call_id(conn: sqlite3.Connection) -> str | None:
            evs = events.events_after(conn, run_id, after_seq=0, limit=100000)
            req_evs = [
                e for e in evs
                if e.node_id == key.node_id
                and e.iteration == key.iteration
                and e.attempt == target_node.attempt
                and e.type == EventType.approval_requested
                and isinstance(e.data, Mapping)
            ]
            if not req_evs:
                return None
            cid = req_evs[-1].data.get("call_id")  # type: ignore[union-attr]
            return str(cid) if cid is not None else None

        call_id = await self.storage.read(_find_pending_call_id)

        approval_payload_id = self.id_generator.payload_id()
        full_approval_payload: dict[str, Any] = {
            "call_id": call_id or "",
            "actor": Actor.user.value,
            "comment": comment or "",
        }
        if feedback is not None:
            full_approval_payload["feedback"] = feedback
        if modified_args is not None:
            full_approval_payload["modified_args"] = dict(modified_args)

        compact_event_data: dict[str, Any] = {
            "call_id": call_id or "",
            "actor": Actor.user.value,
            "comment": (comment or "")[:200],
            "has_modified_args": modified_args is not None,
        }
        if feedback is not None:
            compact_event_data["feedback"] = feedback[:500]

        def _write_approval_payload_and_event(tx) -> None:
            payloads_repo.insert_payload(
                tx.conn,
                PayloadRecord(
                    payload_id=approval_payload_id,
                    run_id=run_id,
                    kind=PayloadKind.tool_args,
                    content=full_approval_payload,
                    created_at=now,
                    expires_at=now + timedelta(days=30),
                ),
            )
            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.approval_approved,
                    run_id=run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=target_node.attempt,
                    payload_id=approval_payload_id,
                    data=compact_event_data,
                ),
                now,
            )

        await self.storage.write(_write_approval_payload_and_event)

        try:
            await apply_node_transition(
                self.storage,
                key,
                NodeTrigger.approved,
                Actor.user,
                now=now,
            )
        except (InvalidTransition, ConcurrentModification, StateMachineError) as exc:
            latest_n = await self.storage.read(lambda conn: nodes.get_node(conn, key))
            raise StateConflictError(
                str(exc),
                current_status=latest_n.status.value if latest_n else None,
            ) from exc

        try:
            new_run_status = await reevaluate_run(self.storage, run_id)
        except (InvalidTransition, ConcurrentModification) as exc:
            latest_r = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
            raise StateConflictError(
                str(exc),
                current_status=latest_r.status.value if latest_r else None,
            ) from exc

        if new_run_status == RunStatus.running:
            await self.resume_run(run_id, wait=wait, _bypass_limit=True)

        return await self.get_run_detail(run_id)

    async def reject_run(
        self,
        run_id: RunId,
        *,
        node_id: SpecId | None = None,
        comment: str | None = None,
        iteration: int = 1,
    ) -> RunDetail:
        """Rejects a pending tool call (waiting_for_approval -> failed with policy_denied)."""
        from agent_runtime.contracts.errors import ErrorCode, StructuredError

        current_run = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
        if current_run is None:
            raise NotFound(f"Run '{run_id}' not found")

        run_nodes = await self.storage.read(lambda conn: nodes.list_nodes(conn, run_id))
        target_node: NodeExecution | None = None
        if node_id is not None:
            target_node = next(
                (n for n in run_nodes if n.key.node_id == node_id and n.key.iteration == iteration),
                None,
            )
            if target_node is None:
                raise NotFound(f"Node '{node_id}' in run '{run_id}' not found")
        else:
            target_node = next(
                (n for n in run_nodes if n.status == NodeStatus.waiting_for_approval),
                None,
            )
            if target_node is None:
                raise StateConflictError(
                    f"Run '{run_id}' has no nodes in 'waiting_for_approval' status (run status='{current_run.status.value}')",
                    current_status=current_run.status.value,
                )

        if target_node.status != NodeStatus.waiting_for_approval:
            raise StateConflictError(
                f"Node '{target_node.key.node_id}' is in status '{target_node.status.value}', expected 'waiting_for_approval'",
                current_status=target_node.status.value,
            )

        key = target_node.key
        now = self.clock.now()
        rej_msg = f"Approval rejected by user: {comment}" if comment else "Approval was rejected by user"
        rej_err = StructuredError.create(code=ErrorCode.policy_denied, message=rej_msg)

        try:
            await apply_node_transition(
                self.storage,
                key,
                NodeTrigger.rejected,
                Actor.user,
                now=now,
                error=rej_err,
            )
        except (InvalidTransition, ConcurrentModification, StateMachineError) as exc:
            latest_n = await self.storage.read(lambda conn: nodes.get_node(conn, key))
            raise StateConflictError(
                str(exc),
                current_status=latest_n.status.value if latest_n else None,
            ) from exc

        await self.storage.write(
            lambda tx: events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.approval_rejected,
                    run_id=run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=target_node.attempt,
                    error_code=ErrorCode.policy_denied,
                    data={
                        "actor": Actor.user.value,
                        "comment": comment or "",
                    },
                ),
                now,
            )
        )

        await cancel_non_terminal_nodes(self.storage, run_id, Actor.user, now)

        latest_run = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
        if latest_run is not None and not is_terminal_run_status(latest_run.status):
            run_trig = (
                RunTrigger.rejected
                if latest_run.status == RunStatus.waiting_for_approval
                else RunTrigger.fatal_error
            )
            try:
                await apply_run_transition(
                    self.storage,
                    run_id,
                    run_trig,
                    Actor.user,
                    now=now,
                    error=rej_err,
                )
            except (InvalidTransition, ConcurrentModification) as exc:
                curr_r = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
                raise StateConflictError(
                    str(exc),
                    current_status=curr_r.status.value if curr_r else None,
                ) from exc

        return await self.get_run_detail(run_id)

    async def list_runs(
        self,
        *,
        statuses: Sequence[RunStatus] | None = None,
        limit: int = 100,
    ) -> list[Run]:
        return await self.storage.read(
            lambda conn: runs.list_all_runs(conn, statuses=statuses, limit=limit)
        )

    async def get_run_detail(self, run_id: RunId) -> RunDetail:
        def _query(
            conn: sqlite3.Connection,
        ) -> tuple[Run | None, list[NodeExecution], list[ToolCallRecord], list[dict[str, Any]]]:
            r = runs.get_run(conn, run_id)
            if r is None:
                return None, [], [], []
            n_list = nodes.list_nodes(conn, run_id)
            open_calls = tool_calls.open_tool_calls(conn, run_id)

            waiting_nodes = {
                (n.key.node_id, n.key.iteration, n.attempt)
                for n in n_list
                if n.status == NodeStatus.waiting_for_approval
            }
            pending_apps: list[dict[str, Any]] = []
            if waiting_nodes:
                evs = events.events_after(conn, run_id, after_seq=0, limit=100000)
                spec_json = runs.get_spec_snapshot(conn, r.spec_hash)
                spec_obj = PipelineSpec.model_validate_json(spec_json) if spec_json else None
                latest_execs: dict[str, NodeExecution] = {}
                for ne in n_list:
                    prev_ne = latest_execs.get(ne.key.node_id)
                    if prev_ne is None or ne.key.iteration >= prev_ne.key.iteration:
                        latest_execs[ne.key.node_id] = ne

                for n_id, it, att in sorted(waiting_nodes):
                    req_evs = [
                        e for e in evs
                        if e.node_id == n_id
                        and e.iteration == it
                        and e.attempt == att
                        and e.type == EventType.approval_requested
                        and isinstance(e.data, Mapping)
                    ]
                    if req_evs:
                        last_req = req_evs[-1]
                        ev_data = dict(last_req.data) if isinstance(last_req.data, Mapping) else {}
                        ev_data.pop("arguments_in_payload", None)

                        if last_req.payload_id is not None:
                            cp_pay = payloads_repo.get_payload(conn, last_req.payload_id)
                            if cp_pay is not None and isinstance(cp_pay.content, Mapping):
                                cp_content = cp_pay.content
                                full_args: Any = None
                                if (
                                    cp_content.get("type") == "approval_checkpoint"
                                    and isinstance(cp_content.get("pending_approval"), Mapping)
                                ):
                                    full_args = cp_content["pending_approval"].get("arguments")
                                elif isinstance(cp_content.get("arguments"), Mapping):
                                    full_args = cp_content.get("arguments")
                                if isinstance(full_args, Mapping):
                                    hydrated = dict(full_args)
                                    if "output" in hydrated and "output_preview" not in hydrated:
                                        hydrated["output_preview"] = (
                                            json.dumps(hydrated["output"], ensure_ascii=False)[:1200]
                                            if hydrated["output"] is not None
                                            else ""
                                        )
                                    ev_data["arguments"] = hydrated

                        if ev_data.get("reason") == "back_edge_exhausted" and "arguments" not in ev_data:
                            last_fb = ""
                            avail_nodes: list[dict[str, Any]] = []
                            if spec_obj is not None:
                                avail_nodes = [
                                    {
                                        "id": ns.id,
                                        "type": ns.type,
                                        "status": latest_execs[ns.id].status.value if ns.id in latest_execs else "pending",
                                    }
                                    for ns in spec_obj.nodes
                                    if ns.type in ("agent", "validator")
                                ]
                                pred_edge = next(
                                    (ed for ed in spec_obj.edges if ed.to == n_id and ed.back_edge is None),
                                    None,
                                )
                                if pred_edge is not None and pred_edge.from_ in latest_execs:
                                    p_out = latest_execs[pred_edge.from_].output
                                    if isinstance(p_out, Mapping):
                                        last_fb = str(
                                            p_out.get("feedback")
                                            or p_out.get("errors")
                                            or p_out.get("summary")
                                            or ""
                                        )
                            ev_data.setdefault("tool", "runtime")
                            ev_data.setdefault("operation", "back_edge_escalated")
                            ev_data["arguments"] = {
                                "reason": "back_edge_exhausted",
                                "from": ev_data.get("from", n_id),
                                "to": ev_data.get("to", ""),
                                "max_traversals": ev_data.get("max_traversals", 3),
                                "last_feedback": last_fb[:1500],
                                "available_nodes": avail_nodes,
                            }
                        pending_apps.append({
                            "node_id": n_id,
                            "iteration": it,
                            "attempt": att,
                            **ev_data,
                        })

            return r, n_list, open_calls, pending_apps

        r, n_list, open_calls, pending_apps = await self.storage.read(_query)
        if r is None:
            raise NotFound(f"Run '{run_id}' not found")
        return RunDetail(
            run=r,
            nodes=tuple(n_list),
            open_intents=tuple(open_calls),
            pending_approvals=tuple(pending_apps),
            error=r.error,
        )

    async def events_after(
        self,
        run_id: RunId | None = None,
        *,
        after: int = 0,
        limit: int = 100,
    ) -> list[Event]:
        return await self.storage.read(
            lambda conn: events.events_after(conn, run_id=run_id, after_seq=after, limit=limit)
        )

    async def reload_mcp_recipes(self) -> dict[str, ResolvedRecipe]:
        if self.mcp_manager is None:
            return {}
        return await self.mcp_manager.reload_recipes()

    async def reload_secrets(self, credentials_ref: str | None = None) -> int:
        return await self.adapter_factory.invalidate_cache(credentials_ref)

    async def wait_for_run(self, run_id: RunId) -> Run:
        task = self._tasks.get(run_id)
        if task and not task.done():
            return await task

        res = await self.storage.read(lambda conn: runs.get_run(conn, run_id))
        if res is None:
            raise NotFound(f"Run '{run_id}' not found")
        return res

    async def shutdown(self, drain_timeout: float = 0.0, force_timeout: float = 5.0) -> None:
        self._shutting_down = True

        try:
            if drain_timeout > 0 and self._runners:
                for runner in list(self._runners.values()):
                    runner.request_drain()

                active_tasks = [t for t in self._tasks.values() if not t.done()]
                if active_tasks:
                    _, pending = await asyncio.wait(active_tasks, timeout=drain_timeout)
                    if not pending:
                        return

            for runner in list(self._runners.values()):
                runner.request_stop()

            active_tasks = [t for t in self._tasks.values() if not t.done()]
            if active_tasks:
                _, pending = await asyncio.wait(active_tasks, timeout=force_timeout)
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
        finally:
            if self.mcp_manager is not None:
                await self.mcp_manager.close_all()
            await self._close_adapters()

    async def _close_adapters(self) -> None:
        for adapter in self.adapter_factory.cache.values():
            aclose_fn = getattr(adapter, "aclose", None)
            if callable(aclose_fn):
                try:
                    res = aclose_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass

    async def recover_all(self) -> ReconciliationReport:
        if sys.platform != "win32":
            raise UnsupportedPlatformError("Agent Runtime currently supports only Windows platform (win32)")

        if self._runs_started_count > 0:
            raise EngineError("recover_all() can only be called on startup before starting any runs.")

        await cleanup_orphan_mcp_processes(self.storage)
        return await reconcile_on_startup(self.storage)

    async def get_run_output(self, run_id: RunId) -> Any:
        def _query(conn: sqlite3.Connection) -> Any:
            run = runs.get_run(conn, run_id)
            if not run:
                raise NotFound(f"Run '{run_id}' not found")
            spec_json = runs.get_spec_snapshot(conn, run.spec_hash)
            if not spec_json:
                raise NotFound(f"Spec for run '{run_id}' not found")
            spec = PipelineSpec.model_validate_json(spec_json)
            output_node = next((n for n in spec.nodes if n.type == "output"), None)
            if not output_node:
                return None
            all_execs = nodes.list_nodes(conn, run_id)
            out_execs = [n for n in all_execs if n.key.node_id == output_node.id and n.output is not None]
            return out_execs[-1].output if out_execs else None

        return await self.storage.read(_query)

    async def list_episodes(
        self,
        workspace: Path | str | None = None,
        limit: int = 10,
    ) -> list[memory_repo.ProjectEpisodeRecord]:
        return await self.storage.read(
            lambda conn: memory_repo.list_episodes(conn, workspace=workspace, limit=limit)
        )

    async def list_skills(
        self,
        workspace: Path | str | None = None,
        profile: str | None = None,
        limit: int = 50,
    ) -> list[memory_repo.LearnedSkillRecord]:
        return await self.storage.read(
            lambda conn: memory_repo.list_skills(conn, workspace=workspace, profile=profile, limit=limit)
        )

    async def add_skill(
        self,
        slug: str,
        title: str,
        content: str,
        *,
        workspace: Path | str | None = None,
        profile: str = "",
    ) -> memory_repo.LearnedSkillRecord:
        now = self.clock.now()
        skill_id = f"skill_{self.id_generator.payload_id()}"
        return await self.storage.write(
            lambda tx: memory_repo.upsert_skill(
                tx.conn,
                skill_id=skill_id,
                slug=slug,
                title=title,
                content=content,
                now=now,
                workspace=workspace,
                profile=profile,
            )
        )

    async def remove_skill(
        self,
        slug: str,
        workspace: Path | str | None = None,
        profile: str | None = None,
    ) -> bool:
        return await self.storage.write(
            lambda tx: memory_repo.delete_skill(tx.conn, slug=slug, workspace=workspace, profile=profile)
        )
