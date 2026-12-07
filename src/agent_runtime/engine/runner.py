import asyncio
from collections.abc import Mapping
from datetime import timedelta
import json
import logging
from pathlib import Path
from typing import Any, cast

from agent_runtime.common.clock import Clock, Sleeper, SystemClock, SystemSleeper
from agent_runtime.common.ids import IdGenerator, RunId, UuidIdGenerator
from agent_runtime.common.redaction import redact_json_data
from agent_runtime.contracts.agent import AllowedTool
from agent_runtime.contracts.base import JsonData, SpecId, UtcDatetime
from agent_runtime.contracts.edges import BackEdgeAction, EdgeSpec
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import Actor, EventDraft, EventType
from agent_runtime.contracts.nodes import (
    AgentNode,
    BaseNode,
    ConditionNode,
    MergeNode,
    MergeStrategy,
    OutputNode,
    ParallelNode,
)
from agent_runtime.contracts.payloads import PayloadKind, PayloadRecord
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.runtime import NodeExecution, NodeKey, Run
from agent_runtime.contracts.states import (
    NodeStatus,
    NodeTrigger,
    RunStatus,
    RunTrigger,
    is_terminal_node_status,
    is_terminal_run_status,
)
from agent_runtime.contracts.tool_calls import ToolEffect
from agent_runtime.engine.config import EngineConfig
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.engine.executors.factory import AdapterFactory, create_node_executor
from agent_runtime.engine.predicates import select_condition_edge
from agent_runtime.engine.preflight import PreflightError, preflight_check
from agent_runtime.engine.principal import RoutingTarget, SkillProposal, ToolGrant, route_feedback_to_nodes
from agent_runtime.engine.resolver import ResolutionError, resolve_node_input
from agent_runtime.engine.retry import calculate_retry
from agent_runtime.engine.scheduler import get_schedulable_triggers
from agent_runtime.engine.termination import cancel_non_terminal_nodes
from agent_runtime.harness.contracts import ApprovalRequiredError
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.storage.database import Storage
from agent_runtime.storage.errors import NotFound
from agent_runtime.storage.repositories import edges as edges_repo
from agent_runtime.storage.repositories import events, nodes, runs
from agent_runtime.storage.repositories import memory as memory_repo
from agent_runtime.storage.repositories import payloads as payloads_repo
from agent_runtime.storage.repositories.nodes import _compact_oversized_output
from agent_runtime.storage.transitions import (
    apply_node_transition,
    apply_run_transition,
    create_iteration_rows,
)
from agent_runtime.validation.graph import (
    ancestors_map,
    build_predecessors,
    build_successors,
    reachable,
    topological_order,
)
from agent_runtime.validation.schema_resolver import SchemaResolver, SnapshotSchemaResolver

logger = logging.getLogger(__name__)


class RunnerStateError(Exception):
    """Raised when the runner encounters an unrecoverable runtime state desynchronization."""


def _latest_nodes_map(node_list: list[NodeExecution]) -> dict[str, NodeExecution]:
    latest: dict[str, NodeExecution] = {}
    for n in node_list:
        existing = latest.get(n.key.node_id)
        if existing is None or n.key.iteration >= existing.key.iteration:
            latest[n.key.node_id] = n
    return latest


def _find_cycle_nodes(spec: PipelineSpec, target_node_id: str, condition_node_id: str) -> list[SpecId]:
    node_ids = [n.id for n in spec.nodes]
    forward_pairs = [(e.from_, e.to) for e in spec.edges if e.back_edge is None]
    fwd_succ = build_successors(node_ids, forward_pairs)
    fwd_pred = build_predecessors(node_ids, forward_pairs)

    from_target = reachable([target_node_id], fwd_succ)
    to_cond = reachable([condition_node_id], fwd_pred)
    in_cycle = from_target & to_cond
    return [n.id for n in spec.nodes if n.id in in_cycle]


class RunRunner:
    def __init__(
        self,
        run_id: RunId,
        storage: Storage,
        adapter_factory: AdapterFactory,
        *,
        schema_resolver: SchemaResolver | None = None,
        mcp_manager: McpSessionManager | None = None,
        config: EngineConfig | None = None,
        clock: Clock | None = None,
        sleeper: Sleeper | None = None,
        id_generator: IdGenerator | None = None,
    ) -> None:
        self.run_id = run_id
        self.storage = storage
        self.adapter_factory = adapter_factory
        self.schema_resolver = schema_resolver
        self.mcp_manager = mcp_manager
        self.config = config or EngineConfig()
        self.clock = clock or SystemClock()
        self.sleeper = sleeper or SystemSleeper()
        self.id_generator = id_generator or UuidIdGenerator()

        self._cancel_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._draining = False
        self._active_tasks: dict[NodeKey, asyncio.Task[None]] = {}
        self._run_schema_resolver: SchemaResolver | None = schema_resolver
        self._disabled_edges: set[tuple[str, str]] = set()
        self._override_edge_for_key: dict[NodeKey, EdgeSpec] = {}
        self._escalated_for_approval: bool = False
        self._targeted_wave_nodes: set[str] = set()
        self._targeted_wave_iter: int | None = None
        self._targeted_instructions: dict[NodeKey, dict[str, Any]] = {}
        self._granted_tools: dict[str, set[str]] = {}
        self._stepback_dependencies: dict[str, set[str]] = {}
        self._stepback_counts: dict[str, int] = {}

    def request_cancel(self) -> None:
        self._cancel_event.set()
        self._wake_event.set()
        for task in self._active_tasks.values():
            task.cancel()

    def request_drain(self) -> None:
        self._draining = True
        self._wake_event.set()

    def request_stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        for task in self._active_tasks.values():
            task.cancel()

    async def run(self) -> Run:
        try:
            return await self._drive()
        finally:
            await self._stop_tasks()
            if self.mcp_manager is not None:
                try:
                    await self.mcp_manager.close_run_sessions(self.run_id)
                except Exception as exc:
                    logger.warning("Error closing MCP sessions for run %s: %s", self.run_id, exc)

    async def _stop_tasks(self) -> None:
        current = asyncio.current_task()
        others = [t for t in self._active_tasks.values() if t is not current and not t.done()]
        for t in others:
            t.cancel()
        if others:
            await asyncio.gather(*others, return_exceptions=True)
        self._active_tasks.clear()

    async def _restore_targeted_wave_state(
        self,
        node_list: list[NodeExecution],
        spec: PipelineSpec,
    ) -> None:
        output_node_ids = {ns.id for ns in spec.nodes if isinstance(ns, OutputNode)}
        out_execs = [
            n
            for n in node_list
            if n.key.node_id in output_node_ids
            and isinstance(n.output, Mapping)
            and n.output.get("status") == "feedback_routed"
        ]
        if not out_execs:
            return

        for routed in sorted(out_execs, key=lambda n: n.key.iteration):
            r_out = routed.output
            if not isinstance(r_out, Mapping):
                continue
            raw_grants = r_out.get("granted_tools")
            if isinstance(raw_grants, Mapping):
                for nid, tlist in raw_grants.items():
                    if isinstance(tlist, list):
                        self._granted_tools.setdefault(str(nid), set()).update(str(t) for t in tlist)

        last_routed = max(out_execs, key=lambda n: n.key.iteration)
        last_out = last_routed.output
        if not isinstance(last_out, Mapping):
            return

        w_iter_raw = last_out.get("wave_iteration", 0)
        w_iter = int(w_iter_raw) if isinstance(w_iter_raw, int) else 0
        if w_iter <= 0:
            return

        wave_execs = [n for n in node_list if n.key.iteration == w_iter]
        if not wave_execs or all(is_terminal_node_status(n.status) for n in wave_execs):
            return

        targets_raw = last_out.get("targets")
        if not isinstance(targets_raw, list):
            return
        feedback_str = str(last_out.get("feedback", ""))
        latest_prev = _latest_nodes_map([n for n in node_list if n.key.iteration < w_iter])

        self._targeted_wave_iter = w_iter
        self._targeted_wave_nodes = set()
        for t in targets_raw:
            if not isinstance(t, Mapping):
                continue
            nid = str(t.get("node_id", ""))
            if not nid:
                continue
            self._targeted_wave_nodes.add(nid)
            prev_n = latest_prev.get(nid)
            self._targeted_instructions[NodeKey.of(self.run_id, cast(SpecId, nid), w_iter)] = {
                "user_feedback": feedback_str,
                "principal_instructions": str(t.get("instructions") or feedback_str),
                "feedback": str(t.get("instructions") or feedback_str),
                "previous_output": prev_n.output if prev_n else None,
            }

    def _compute_targeted_wave_scheduling(
        self,
        spec: PipelineSpec,
        node_map: Mapping[str, NodeExecution],
    ) -> tuple[frozenset[str], frozenset[str]]:
        blocked: set[str] = set()
        override_ready: set[str] = set()

        for requester_id, up_ids in list(self._stepback_dependencies.items()):
            unresolved_ups = [
                uid for uid in up_ids
                if uid in node_map and not is_terminal_node_status(node_map[uid].status)
            ]
            if unresolved_ups:
                blocked.add(requester_id)
                for uid in unresolved_ups:
                    if node_map[uid].status == NodeStatus.pending:
                        override_ready.add(uid)
            else:
                req_exec = node_map.get(requester_id)
                if req_exec is not None and req_exec.status == NodeStatus.pending:
                    override_ready.add(requester_id)
                self._stepback_dependencies.pop(requester_id, None)

        if self._targeted_wave_nodes and self._targeted_wave_iter is not None:
            unfinished_targets = {
                nid
                for nid in self._targeted_wave_nodes
                if nid in node_map and not is_terminal_node_status(node_map[nid].status)
            }

            if not unfinished_targets:
                for n_spec in spec.nodes:
                    if isinstance(n_spec, OutputNode):
                        out_exec = node_map.get(n_spec.id)
                        if (
                            out_exec
                            and out_exec.key.iteration == self._targeted_wave_iter
                            and out_exec.status == NodeStatus.pending
                        ):
                            override_ready.add(n_spec.id)
            else:
                node_ids = [n.id for n in spec.nodes]
                fwd_pairs = [(e.from_, e.to) for e in spec.edges if e.back_edge is None]
                fwd_preds = build_predecessors(node_ids, fwd_pairs)
                anc_map: dict[str, frozenset[str]] = {}
                topo = topological_order(node_ids, fwd_pairs)
                if topo.is_acyclic:
                    anc_map = ancestors_map(topo.order, fwd_preds)

                for n_spec in spec.nodes:
                    if isinstance(n_spec, OutputNode):
                        blocked.add(n_spec.id)

                for tid in unfinished_targets:
                    t_exec = node_map.get(tid)
                    if t_exec is None or t_exec.status != NodeStatus.pending:
                        continue
                    t_ancestors = anc_map.get(tid, frozenset())
                    if any(a in unfinished_targets for a in t_ancestors):
                        blocked.add(tid)
                    else:
                        override_ready.add(tid)

        return frozenset(blocked), frozenset(override_ready)

    async def _load_node_approval_resolution(
        self,
        key: NodeKey,
        attempt: int,
    ) -> dict[str, Any] | None:
        def _query(conn) -> dict[str, Any] | None:
            evs = events.events_after(conn, self.run_id, after_seq=0, limit=100000)
            node_evs = [
                e
                for e in evs
                if e.node_id == key.node_id and e.iteration == key.iteration and e.attempt == attempt
            ]
            last_req_seq = -1
            last_approved: dict[str, Any] | None = None
            for e in node_evs:
                if e.type == EventType.approval_requested:
                    last_req_seq = e.seq
                    last_approved = None
                elif e.type == EventType.approval_approved and e.seq > last_req_seq and isinstance(e.data, Mapping):
                    merged = dict(e.data)
                    if e.payload_id is not None:
                        pay = payloads_repo.get_payload(conn, e.payload_id)
                        if pay is not None and isinstance(pay.content, Mapping):
                            merged.update(pay.content)
                    last_approved = merged
            return last_approved

        return await self.storage.read(_query)

    async def _read_snapshot(self) -> tuple[Run, list[NodeExecution]]:
        def _query(conn) -> tuple[Run | None, list[NodeExecution]]:
            r = runs.get_run(conn, self.run_id)
            n_list = nodes.list_nodes(conn, self.run_id)
            return r, n_list

        current_run, node_list = await self.storage.read(_query)
        if current_run is None:
            raise NotFound(f"Run '{self.run_id}' not found")
        return current_run, node_list

    async def _drive(self) -> Run:
        current_run, node_list = await self._read_snapshot()
        if is_terminal_run_status(current_run.status):
            return current_run

        def _load_spec_and_schemas(conn) -> tuple[str | None, dict[str, dict[str, Any]]]:
            s_json = runs.get_spec_snapshot(conn, current_run.spec_hash)
            sch_dict = runs.get_schemas_snapshot(conn, current_run.spec_hash)
            return s_json, sch_dict

        spec_json, schemas_dict = await self.storage.read(_load_spec_and_schemas)
        if spec_json is None:
            raise NotFound(f"Spec snapshot '{current_run.spec_hash}' not found")

        if schemas_dict or self.schema_resolver is not None:
            self._run_schema_resolver = SnapshotSchemaResolver(
                schemas_dict,
                fallback=self.schema_resolver,
            )

        spec = PipelineSpec.model_validate_json(spec_json)
        await self._restore_targeted_wave_state(node_list, spec)

        effective_ws: Path | None = None
        if current_run.workspace:
            effective_ws = Path(current_run.workspace)
        elif self.mcp_manager is not None and self.mcp_manager.workspace_dir is not None:
            effective_ws = self.mcp_manager.workspace_dir

        recipe_map = (
            {k: v.recipe for k, v in self.mcp_manager.recipes.items()}
            if self.mcp_manager is not None
            else None
        )

        try:
            preflight_check(
                spec,
                mcp_recipes=recipe_map,
                secret_store=self.mcp_manager.secret_store if self.mcp_manager else None,
                workspace_dir=effective_ws,
                storage_home=self.mcp_manager.storage_home if self.mcp_manager else None,
            )
        except PreflightError as pe:
            return await self._terminate_run(
                RunTrigger.fatal_error,
                Actor.engine,
                error=pe.error,
            )

        if current_run.status == RunStatus.created:
            await apply_run_transition(
                storage=self.storage,
                run_id=self.run_id,
                trigger=RunTrigger.started,
                actor=Actor.engine,
            )
            current_run, node_list = await self._read_snapshot()

        if current_run.status != RunStatus.running:
            return current_run

        for n in node_list:
            if n.status == NodeStatus.running and n.key not in self._active_tasks:
                def _is_just_approved(conn, nk=n.key) -> bool:
                    evs = events.events_after(conn, self.run_id, after_seq=0, limit=100000)
                    node_trans = [
                        e
                        for e in evs
                        if e.node_id == nk.node_id
                        and e.iteration == nk.iteration
                        and e.type.value == "node.transition"
                    ]
                    if not node_trans:
                        return False
                    last_data = node_trans[-1].data
                    trig = getattr(last_data, "trigger", None)
                    return trig == NodeTrigger.approved or trig == "approved"

                if await self.storage.read(_is_just_approved):
                    task = asyncio.create_task(self._execute_node(n.key, spec))
                    self._active_tasks[n.key] = task
                else:
                    raise RunnerStateError(
                        f"Node '{n.key.node_id}' is in 'running' status without an active task. "
                        "Reconciliation (recover_all) must be performed before resuming."
                    )

        idle_pass_count = 0
        MAX_IDLE_PASSES = 50

        while True:
            if self._stop_event.is_set():
                break

            current_run, node_list = await self._read_snapshot()
            if is_terminal_run_status(current_run.status) or current_run.status != RunStatus.running:
                break

            node_map = _latest_nodes_map(node_list)
            statuses = {nid: n.status for nid, n in node_map.items()}

            if self._cancel_event.is_set():
                return await self._terminate_run(RunTrigger.cancel_requested, Actor.user)

            failed_node = next((n for n in node_map.values() if n.status == NodeStatus.failed), None)
            if failed_node is not None:
                terminated_run = await self._terminate_run(
                    RunTrigger.fatal_error,
                    Actor.engine,
                    error=failed_node.error,
                )
                if terminated_run.status == RunStatus.failed:
                    await self._record_project_episode(
                        current_run,
                        list(node_map.values()),
                        outcome_status="failed",
                    )
                return terminated_run

            if self._escalated_for_approval and not self._active_tasks:
                await apply_run_transition(
                    storage=self.storage,
                    run_id=self.run_id,
                    trigger=RunTrigger.approval_requested,
                    actor=Actor.engine,
                )
                break

            if all(is_terminal_node_status(n.status) for n in node_map.values()):
                await apply_run_transition(
                    storage=self.storage,
                    run_id=self.run_id,
                    trigger=RunTrigger.succeeded,
                    actor=Actor.engine,
                )
                await self._record_project_episode(current_run, list(node_map.values()))
                break

            if (
                any(n.status == NodeStatus.waiting_for_approval for n in node_map.values())
                and not self._active_tasks
                and not any(n.status == NodeStatus.ready for n in node_map.values())
            ):
                await apply_run_transition(
                    storage=self.storage,
                    run_id=self.run_id,
                    trigger=RunTrigger.approval_requested,
                    actor=Actor.engine,
                )
                break

            if self._draining and not self._active_tasks:
                break

            retry_times = {
                nid: n.retry_at
                for nid, n in node_map.items()
                if n.status == NodeStatus.retry_wait and n.retry_at is not None
            }
            blocked_ids, override_ready = self._compute_targeted_wave_scheduling(spec, node_map)
            sched_actions = get_schedulable_triggers(
                spec,
                statuses,
                retry_at_times=retry_times,
                now=self.clock.now(),
                disabled_forward_edges=frozenset(self._disabled_edges),
                blocked_node_ids=blocked_ids,
                override_ready_nodes=override_ready,
            )

            triggers_applied = 0
            for action in sched_actions:
                key = node_map[action.node_id].key
                db_n = await self.storage.read(lambda conn: nodes.get_node(conn, key))
                if db_n is None or is_terminal_node_status(db_n.status):
                    continue
                try:
                    await apply_node_transition(
                        storage=self.storage,
                        key=key,
                        trigger=action.trigger,
                        actor=Actor.engine,
                    )
                    triggers_applied += 1
                except Exception as exc:
                    logger.warning("Failed applying trigger %s to %s: %s", action.trigger, key, exc)

            current_run, node_list = await self._read_snapshot()
            if is_terminal_run_status(current_run.status):
                break

            if triggers_applied > 0:
                idle_pass_count = 0
                continue

            if self._cancel_event.is_set():
                return await self._terminate_run(RunTrigger.cancel_requested, Actor.user)

            node_map = _latest_nodes_map(node_list)
            ready_nodes = [
                n
                for n in node_map.values()
                if n.status == NodeStatus.ready and n.key not in self._active_tasks
            ]
            nodes_launched = 0
            if not self._draining:
                available_slots = max(0, self.config.max_parallel_nodes - len(self._active_tasks))
                for n in ready_nodes[:available_slots]:
                    try:
                        await apply_node_transition(
                            storage=self.storage,
                            key=n.key,
                            trigger=NodeTrigger.started,
                            actor=Actor.engine,
                        )
                    except Exception as start_exc:
                        logger.error("Failed transitioning node %s to started: %s", n.key, start_exc)
                        continue

                    task = asyncio.create_task(self._execute_node(n.key, spec))
                    self._active_tasks[n.key] = task
                    nodes_launched += 1

            has_waiting_nodes = any(
                n.status in (NodeStatus.retry_wait, NodeStatus.waiting_for_approval)
                for n in node_map.values()
            )

            if nodes_launched > 0 or has_waiting_nodes:
                idle_pass_count = 0
            else:
                idle_pass_count += 1

            if idle_pass_count > MAX_IDLE_PASSES and not self._active_tasks and not has_waiting_nodes:
                deadlock_err = StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"Pipeline loop stuck without progress for {MAX_IDLE_PASSES} passes.",
                )
                return await self._terminate_run(RunTrigger.fatal_error, Actor.engine, error=deadlock_err)

            await self._wait_step(list(node_map.values()))
            await self._reap_tasks()

        final_run, _ = await self._read_snapshot()
        return final_run

    async def _wait_step(self, node_list: list[NodeExecution]) -> None:
        wait_set: set[asyncio.Future[Any]] = set(self._active_tasks.values())
        cancel_task = asyncio.create_task(self._cancel_event.wait())
        stop_task = asyncio.create_task(self._stop_event.wait())
        wake_task = asyncio.create_task(self._wake_event.wait())
        wait_set.update({cancel_task, stop_task, wake_task})

        delay = float(self.config.poll_interval_seconds)

        retry_at_times: list[UtcDatetime] = [
            n.retry_at
            for n in node_list
            if n.status == NodeStatus.retry_wait and n.retry_at is not None
        ]
        if retry_at_times:
            min_retry = min(retry_at_times)
            sec_until_retry = max(0.001, (min_retry - self.clock.now()).total_seconds())
            if not self._active_tasks:
                delay = sec_until_retry
            else:
                delay = min(delay, sec_until_retry)

        timer_task = asyncio.create_task(self.sleeper.sleep(delay))
        wait_set.add(timer_task)

        try:
            await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
            if self._wake_event.is_set():
                self._wake_event.clear()
        finally:
            cleanup: list[asyncio.Task[Any]] = [cancel_task, stop_task, wake_task, timer_task]
            for extra in cleanup:
                if not extra.done():
                    extra.cancel()
            await asyncio.gather(*cleanup, return_exceptions=True)

    async def _reap_tasks(self) -> None:
        completed_keys = [k for k, t in self._active_tasks.items() if t.done()]
        for key in completed_keys:
            task = self._active_tasks.pop(key)
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.error("Node task %s crashed: %s", key, exc, exc_info=exc)
                    db_node = await self.storage.read(lambda conn: nodes.get_node(conn, key))
                    if db_node and db_node.status == NodeStatus.running:
                        err = StructuredError.create(code=ErrorCode.internal_error, message=f"Task crashed: {exc}")
                        try:
                            await apply_node_transition(
                                self.storage, key, NodeTrigger.fatal_error, Actor.engine, error=err
                            )
                        except Exception as t_exc:
                            logger.critical("Failed marking crashed node fatal: %s", t_exc)

    async def _record_project_episode(
        self,
        current_run: Run,
        final_nodes: list[NodeExecution],
        *,
        outcome_status: str = "succeeded",
    ) -> None:
        if not current_run.workspace:
            return
        try:
            task_value = (
                next(
                    (current_run.input.get(name) for name in ("task", "prompt", "initial_task", "user_prompt") if current_run.input.get(name)),
                    None,
                )
                if isinstance(current_run.input, Mapping)
                else None
            )
            task_str = str(task_value) if task_value is not None else json.dumps(current_run.input, ensure_ascii=False)
            out_node = next(
                (n for n in reversed(final_nodes) if n.output is not None),
                None,
            )
            if outcome_status == "failed":
                failed_node = next((node for node in final_nodes if node.status == NodeStatus.failed), None)
                failure_detail = failed_node.error.message if failed_node and failed_node.error else "Unknown node failure"
                outcome_str = (
                    f"Failed at node '{failed_node.key.node_id}': {failure_detail}"
                    if failed_node else f"Run failed: {failure_detail}"
                )
            else:
                outcome_str = (
                    json.dumps(out_node.output, ensure_ascii=False)
                    if out_node is not None
                    else "Run succeeded"
                )

            def _save_ep(tx) -> None:
                cursor = tx.conn.execute(
                    "SELECT relative_path FROM artifacts WHERE run_id = ? ORDER BY created_at ASC;",
                    (str(self.run_id),),
                )
                art_paths = tuple(dict.fromkeys(r[0] for r in cursor.fetchall()))
                ep = memory_repo.ProjectEpisodeRecord(
                    episode_id=f"ep_{self.run_id}",
                    run_id=str(self.run_id),
                    pipeline_id=str(current_run.pipeline_id),
                    workspace=current_run.workspace or "",
                    task_summary=task_str[:500],
                    outcome_summary=outcome_str[:500],
                    outcome_status=outcome_status,
                    artifacts=art_paths,
                    created_at=self.clock.now(),
                )
                memory_repo.insert_episode(tx.conn, ep)

            await self.storage.write(_save_ep)
            recent_episodes = await self.storage.read(
                lambda conn: memory_repo.list_episodes(conn, workspace=current_run.workspace, limit=50)
            )
            await asyncio.to_thread(
                memory_repo.write_repeated_task_hook_proposals,
                current_run.workspace,
                recent_episodes,
                now=self.clock.now(),
            )
        except Exception as exc:
            logger.debug("Could not record project episode or hook proposal for run %s: %s", self.run_id, exc)

    def _extract_last_feedback(
        self,
        spec: PipelineSpec,
        condition_node_id: str,
        back_edge: EdgeSpec | None,
        node_outputs: Mapping[str, Any],
    ) -> str:
        if back_edge is not None:
            for im in back_edge.input_mapping:
                if im.from_.node_id and im.from_.node_id in node_outputs:
                    src_out = node_outputs[im.from_.node_id]
                    if isinstance(src_out, Mapping):
                        fb = src_out.get("feedback") or src_out.get("errors") or src_out
                        return str(fb)
        pred_id = next((e.from_ for e in spec.edges if e.to == condition_node_id and e.back_edge is None), None)
        if pred_id and pred_id in node_outputs:
            src_out = node_outputs[pred_id]
            if isinstance(src_out, Mapping):
                fb = src_out.get("feedback") or src_out.get("errors") or src_out.get("summary") or src_out
                return str(fb)
        return ""

    async def _execute_condition_node(
        self,
        key: NodeKey,
        node_spec: ConditionNode,
        spec: PipelineSpec,
    ) -> None:
        current_run, node_list = await self._read_snapshot()
        current_node = next((n for n in node_list if n.key == key), None)
        attempt = current_node.attempt if current_node else 1
        latest_map = _latest_nodes_map(node_list)
        node_outputs = {
            nid: n.output
            for nid, n in latest_map.items()
            if n.status == NodeStatus.succeeded
        }

        outgoing = [
            (idx, e)
            for idx, e in enumerate(spec.edges)
            if e.from_ == key.node_id
        ]

        resolution = await self._load_node_approval_resolution(key, attempt)
        if resolution is not None:
            mod_args = resolution.get("modified_args") if isinstance(resolution.get("modified_args"), Mapping) else {}
            user_fb = str(resolution.get("feedback") or "").strip()

            if bool(mod_args.get("force_pass")):
                fwd_edge = next(
                    (e for _, e in outgoing if e.back_edge is None and not e.is_default),
                    None,
                ) or next((e for _, e in outgoing if e.back_edge is None), None)

                if fwd_edge is not None:
                    for _, other_edge in outgoing:
                        if other_edge.back_edge is None and other_edge.to != fwd_edge.to:
                            self._disabled_edges.add((other_edge.from_, other_edge.to))
                        elif other_edge.to == fwd_edge.to:
                            self._disabled_edges.discard((other_edge.from_, other_edge.to))

                    await apply_node_transition(
                        storage=self.storage,
                        key=key,
                        trigger=NodeTrigger.succeeded,
                        actor=Actor.user,
                        output=cast(JsonData, {"selected_target": str(fwd_edge.to), "forced_by_human": True}),
                    )
                    self._wake_event.set()
                    return

            back_entries = [(idx, e) for idx, e in outgoing if e.back_edge is not None]
            back_indices = [idx for idx, _ in back_entries]
            if back_indices:
                placeholders = ",".join("?" for _ in back_indices)
                await self.storage.write(
                    lambda tx: tx.conn.execute(
                        f"DELETE FROM edge_traversals WHERE run_id = ? AND edge_index IN ({placeholders});",
                        (str(self.run_id), *back_indices),
                    )
                )

            primary_back_edge = back_entries[0][1] if back_entries else None
            last_val_fb = self._extract_last_feedback(spec, key.node_id, primary_back_edge, node_outputs)
            combined_fb = user_fb
            if last_val_fb and last_val_fb not in user_fb:
                combined_fb = (
                    f"{user_fb}\n\n[Last Validation Errors]:\n{last_val_fb}"
                    if user_fb
                    else last_val_fb
                )

            raw_explicit = mod_args.get("target_nodes")
            explicit_targets: list[SpecId] = (
                [cast(SpecId, str(x).strip()) for x in raw_explicit if str(x).strip()]
                if isinstance(raw_explicit, list)
                else []
            )
            valid_worker_ids = {n.id for n in spec.nodes if n.type in ("agent", "validator")}
            chosen_targets: list[SpecId] = [tid for tid in explicit_targets if tid in valid_worker_ids]

            if not chosen_targets and user_fb and bool(mod_args.get("route_via_principal")):
                ws_dir = Path(current_run.workspace) if current_run.workspace else None
                avail_tools = sorted(self.mcp_manager.recipes.keys()) if self.mcp_manager else []
                plan = await route_feedback_to_nodes(
                    spec=spec,
                    run_id=self.run_id,
                    review_key=key,
                    user_feedback=combined_fb,
                    node_map=latest_map,
                    adapter_factory=self.adapter_factory,
                    storage=self.storage,
                    id_generator=self.id_generator,
                    workspace_dir=ws_dir,
                    available_mcp_tools=avail_tools,
                )
                chosen_targets = [t.node_id for t in plan.targets]
                for t in plan.targets:
                    combined_fb = t.instructions or combined_fb

            if not chosen_targets:
                retry_t = mod_args.get("retry_target")
                if isinstance(retry_t, str) and retry_t.strip() in valid_worker_ids:
                    chosen_targets = [cast(SpecId, retry_t.strip())]
                elif primary_back_edge is not None:
                    chosen_targets = [primary_back_edge.to]
                else:
                    pred_id = next((e.from_ for _, e in outgoing if e.back_edge is None), None)
                    if pred_id:
                        chosen_targets = [cast(SpecId, pred_id)]

            if chosen_targets:
                next_iter = max(n.key.iteration for n in node_list) + 1
                cycle_nodes = _find_cycle_nodes(spec, chosen_targets[0], key.node_id)
                for tid in chosen_targets:
                    if tid not in cycle_nodes:
                        cycle_nodes.append(tid)
                if key.node_id not in cycle_nodes:
                    cycle_nodes.append(key.node_id)

                cycle_set = set(cycle_nodes)
                self._disabled_edges = {
                    pair
                    for pair in self._disabled_edges
                    if pair[0] not in cycle_set and pair[1] not in cycle_set
                }
                if primary_back_edge is not None:
                    self._override_edge_for_key[NodeKey.of(self.run_id, chosen_targets[0], next_iter)] = primary_back_edge

                for tid in chosen_targets:
                    prev_n = latest_map.get(tid)
                    self._targeted_instructions[NodeKey.of(self.run_id, tid, next_iter)] = {
                        "user_feedback": user_fb or combined_fb,
                        "principal_instructions": combined_fb,
                        "feedback": combined_fb,
                        "previous_output": prev_n.output if prev_n else None,
                    }

                await create_iteration_rows(
                    self.storage,
                    self.run_id,
                    cycle_nodes,
                    next_iter,
                    now=self.clock.now(),
                )
                await apply_node_transition(
                    storage=self.storage,
                    key=key,
                    trigger=NodeTrigger.succeeded,
                    actor=Actor.user,
                    output=cast(
                        JsonData,
                        {
                            "selected_target": str(chosen_targets[0]),
                            "human_retry": True,
                            "next_iteration": next_iter,
                        },
                    ),
                )
                self._wake_event.set()
                return

        selected = select_condition_edge(
            outgoing,
            run_input=current_run.input,
            node_outputs=node_outputs,
        )

        if selected is None:
            err = StructuredError.create(
                code=ErrorCode.internal_error,
                message=f"Condition node '{key.node_id}' matched no branch and has no default edge.",
            )
            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.fatal_error,
                actor=Actor.engine,
                error=err,
            )
            self._wake_event.set()
            return

        selected_idx, selected_edge = selected

        if selected_edge.back_edge is None:
            for _, other_edge in outgoing:
                if other_edge.back_edge is None and other_edge.to != selected_edge.to:
                    self._disabled_edges.add((other_edge.from_, other_edge.to))
                elif other_edge.to == selected_edge.to:
                    self._disabled_edges.discard((other_edge.from_, other_edge.to))

            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.succeeded,
                actor=Actor.engine,
                output=cast(JsonData, {"selected_target": str(selected_edge.to), "edge_index": selected_idx}),
            )
            self._wake_event.set()
            return

        policy = selected_edge.back_edge
        traversal_count = await self.storage.write(
            lambda tx: edges_repo.increment_edge_traversal(tx.conn, self.run_id, selected_idx)
        )

        if traversal_count <= policy.max_traversals:
            cycle_nodes = _find_cycle_nodes(spec, selected_edge.to, key.node_id)
            next_iter = max(n.key.iteration for n in node_list) + 1

            cycle_set = set(cycle_nodes)
            self._disabled_edges = {
                pair
                for pair in self._disabled_edges
                if pair[0] not in cycle_set and pair[1] not in cycle_set
            }

            target_next_key = NodeKey.of(self.run_id, selected_edge.to, next_iter)
            self._override_edge_for_key[target_next_key] = selected_edge

            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.succeeded,
                actor=Actor.engine,
                output=cast(
                    JsonData,
                    {
                        "selected_target": str(selected_edge.to),
                        "edge_index": selected_idx,
                        "next_iteration": next_iter,
                    },
                ),
            )
            await create_iteration_rows(
                self.storage,
                self.run_id,
                cycle_nodes,
                next_iter,
                now=self.clock.now(),
            )
            self._wake_event.set()
            return

        last_feedback = self._extract_last_feedback(spec, key.node_id, selected_edge, node_outputs)

        match policy.on_exhausted:
            case BackEdgeAction.fail:
                reason_hint = f" Last feedback: {last_feedback[:260]}" if last_feedback else ""
                err = StructuredError.create(
                    code=ErrorCode.back_edge_exhausted,
                    message=(
                        f"Back-edge '{selected_edge.from_}' -> '{selected_edge.to}' exhausted "
                        f"max_traversals ({policy.max_traversals}).{reason_hint}"
                    ),
                )
                await apply_node_transition(
                    storage=self.storage,
                    key=key,
                    trigger=NodeTrigger.fatal_error,
                    actor=Actor.engine,
                    error=err,
                )

            case BackEdgeAction.fallback:
                fb_node = policy.fallback_node
                for _, other_edge in outgoing:
                    if other_edge.back_edge is None:
                        if other_edge.to == fb_node:
                            self._disabled_edges.discard((other_edge.from_, other_edge.to))
                        else:
                            self._disabled_edges.add((other_edge.from_, other_edge.to))
                await apply_node_transition(
                    storage=self.storage,
                    key=key,
                    trigger=NodeTrigger.succeeded,
                    actor=Actor.engine,
                    output=cast(JsonData, {"selected_target": str(fb_node) if fb_node else None, "fallback": True}),
                )

            case BackEdgeAction.escalate:
                now = self.clock.now()
                call_id = f"call_escalate_{str(self.run_id)[:8]}_{key.iteration}_{attempt}"
                cp_payload_id = self.id_generator.payload_id()
                available_nodes = [
                    {
                        "id": n.id,
                        "type": n.type,
                        "status": latest_map[n.id].status.value if n.id in latest_map else "pending",
                    }
                    for n in spec.nodes
                    if n.type in ("agent", "validator")
                ]
                esc_args = {
                    "reason": "back_edge_exhausted",
                    "from": str(selected_edge.from_),
                    "to": str(selected_edge.to),
                    "max_traversals": policy.max_traversals,
                    "last_feedback": last_feedback[:1500],
                    "available_nodes": available_nodes,
                }

                def _write_esc(tx) -> None:
                    payloads_repo.insert_payload(
                        tx.conn,
                        PayloadRecord(
                            payload_id=cp_payload_id,
                            run_id=self.run_id,
                            kind=PayloadKind.tool_args,
                            content=redact_json_data({
                                "type": "back_edge_escalation",
                                "iteration": key.iteration,
                                "arguments": {**esc_args, "last_feedback": last_feedback},
                            }),
                            created_at=now,
                            expires_at=now + timedelta(days=30),
                        ),
                    )
                    events.insert_event(
                        tx.conn,
                        EventDraft(
                            type=EventType.approval_requested,
                            run_id=self.run_id,
                            node_id=key.node_id,
                            iteration=key.iteration,
                            attempt=attempt,
                            error_code=ErrorCode.back_edge_exhausted,
                            payload_id=cp_payload_id,
                            data=redact_json_data({
                                "call_id": call_id,
                                "tool": "runtime",
                                "operation": "back_edge_escalated",
                                "effect": "destructive",
                                "reason": "back_edge_exhausted",
                                "from": str(selected_edge.from_),
                                "to": str(selected_edge.to),
                                "max_traversals": policy.max_traversals,
                                "arguments_in_payload": True,
                            }),
                        ),
                        now,
                    )

                await self.storage.write(_write_esc)
                self._escalated_for_approval = True
                await apply_node_transition(
                    storage=self.storage,
                    key=key,
                    trigger=NodeTrigger.approval_requested,
                    actor=Actor.engine,
                )

        self._wake_event.set()

    async def _handle_agent_upstream_stepback(
        self,
        *,
        key: NodeKey,
        spec: PipelineSpec,
        output: Mapping[str, Any],
        node_list: list[NodeExecution],
    ) -> bool:
        """Steps back to an upstream owner node to add missing symbols and re-runs the current node."""
        if self._stepback_counts.get(key.node_id, 0) >= 2:
            return False

        raw_reqs = output.get("missing_upstream")
        if not isinstance(raw_reqs, list) or not raw_reqs:
            return False

        node_ids = [n.id for n in spec.nodes]
        fwd_pairs = [(e.from_, e.to) for e in spec.edges if e.back_edge is None]
        topo = topological_order(node_ids, fwd_pairs)
        anc_set = (
            ancestors_map(topo.order, build_predecessors(node_ids, fwd_pairs)).get(key.node_id, frozenset())
            if topo.is_acyclic
            else frozenset()
        )
        agent_ancestors = [
            n for n in spec.nodes
            if isinstance(n, AgentNode) and n.id != key.node_id and (not anc_set or n.id in anc_set)
        ]

        def _find_owner_in_db(conn, rel_path: str) -> str | None:
            cur = conn.execute(
                """
                SELECT node_id FROM artifacts
                WHERE run_id = ? AND LOWER(relative_path) = ?
                ORDER BY created_at DESC LIMIT 1;
                """,
                (str(self.run_id), rel_path.lower()),
            )
            row = cur.fetchone()
            return str(row[0]) if row else None

        grouped_by_owner: dict[str, list[dict[str, Any]]] = {}
        for item in raw_reqs:
            if not isinstance(item, Mapping):
                continue
            target_f = str(item.get("target_file") or item.get("file") or "").strip().replace("\\", "/").lstrip("./")
            if not target_f:
                continue

            owner_id = await self.storage.read(lambda conn, tf=target_f: _find_owner_in_db(conn, tf))
            if not owner_id or owner_id == key.node_id:
                owner_node = next(
                    (an for an in agent_ancestors if target_f.lower() in an.config.task_instructions.lower()),
                    None,
                )
                if owner_node is None:
                    stem_low = Path(target_f).stem.lower()
                    parent_low = Path(target_f).parent.name.lower()
                    owner_node = next(
                        (
                            an
                            for an in agent_ancestors
                            if stem_low in an.config.task_instructions.lower()
                            or (parent_low and parent_low in an.id.lower())
                        ),
                        None,
                    )
                owner_id = owner_node.id if owner_node is not None else None

            if owner_id and owner_id != key.node_id and any(n.id == owner_id for n in spec.nodes):
                grouped_by_owner.setdefault(owner_id, []).append({
                    "target_file": target_f,
                    "symbol": str(item.get("symbol") or ""),
                    "signature": str(item.get("signature") or ""),
                    "description": str(item.get("description") or ""),
                })

        if not grouped_by_owner:
            return False

        self._stepback_counts[key.node_id] = self._stepback_counts.get(key.node_id, 0) + 1
        next_iter = max(n.key.iteration for n in node_list) + 1
        latest_map = _latest_nodes_map(node_list)

        owner_ids: list[SpecId] = [cast(SpecId, oid) for oid in grouped_by_owner.keys()]
        row_ids: list[SpecId] = [*owner_ids, key.node_id]

        for oid_str, req_items in grouped_by_owner.items():
            oid = cast(SpecId, oid_str)
            prev_up = latest_map.get(oid_str)
            self._targeted_instructions[NodeKey.of(self.run_id, oid, next_iter)] = {
                "missing_upstream_requests": req_items,
                "previous_output": prev_up.output if prev_up else None,
            }

        added_summary = "; ".join(
            f"{it['target_file']}:{it['symbol']}" for reqs in grouped_by_owner.values() for it in reqs
        )
        self._targeted_instructions[NodeKey.of(self.run_id, key.node_id, next_iter)] = {
            "principal_instructions": (
                f"Upstream node(s) {list(grouped_by_owner.keys())} have now implemented: {added_summary}. "
                "Inspect the updated files via 'workspace_symbol_map' / 'fs__read_range' and complete/update your files cleanly."
            ),
            "previous_output": output,
        }
        self._stepback_dependencies[str(key.node_id)] = set(grouped_by_owner.keys())

        await create_iteration_rows(
            self.storage,
            self.run_id,
            row_ids,
            next_iter,
            now=self.clock.now(),
        )
        await apply_node_transition(
            storage=self.storage,
            key=key,
            trigger=NodeTrigger.succeeded,
            actor=Actor.engine,
            output=_compact_oversized_output(dict(output)),
        )
        self._wake_event.set()
        return True

    async def _cancel_sibling_branches_for_first_success(
        self,
        merge_key: NodeKey,
        spec: PipelineSpec,
    ) -> None:
        incoming_sources = {
            e.from_
            for e in spec.edges
            if e.to == merge_key.node_id and e.back_edge is None
        }
        _, node_list = await self._read_snapshot()
        latest_map = _latest_nodes_map(node_list)

        for src_id in incoming_sources:
            src_exec = latest_map.get(src_id)
            if src_exec is None or is_terminal_node_status(src_exec.status):
                continue
            running_task = self._active_tasks.pop(src_exec.key, None)
            if running_task is not None and not running_task.done():
                running_task.cancel()
                await asyncio.gather(running_task, return_exceptions=True)
            try:
                await apply_node_transition(
                    storage=self.storage,
                    key=src_exec.key,
                    trigger=NodeTrigger.cancel_requested,
                    actor=Actor.engine,
                )
            except Exception as exc:
                logger.debug("Could not cancel slower branch %s: %s", src_exec.key, exc)

    async def _execute_node(self, key: NodeKey, spec: PipelineSpec) -> None:
        node_spec = next(n for n in spec.nodes if n.id == key.node_id)

        if isinstance(node_spec, ConditionNode):
            await self._execute_condition_node(key, node_spec, spec)
            return

        current_run, node_list = await self._read_snapshot()
        current_node = next((n for n in node_list if n.key == key), None)
        attempt = current_node.attempt if current_node else 1

        latest_map = _latest_nodes_map(node_list)
        node_outputs: dict[str, Any] = {}
        for n in node_list:
            if n.status == NodeStatus.succeeded:
                node_outputs[n.key.node_id] = n.output

        try:
            if isinstance(node_spec, MergeNode):
                incoming_edges = [
                    e
                    for e in spec.edges
                    if e.to == key.node_id
                    and e.back_edge is None
                    and (e.from_, e.to) not in self._disabled_edges
                    and e.from_ in node_outputs
                ]
                merged_input: dict[str, Any] = {}
                for in_edge in incoming_edges:
                    if in_edge.input_mapping:
                        try:
                            part = resolve_node_input(
                                edge=in_edge,
                                run_input=current_run.input,
                                node_outputs=node_outputs,
                            )
                        except ResolutionError:
                            part = node_outputs.get(in_edge.from_)
                        if isinstance(part, Mapping):
                            merged_input.update(part)
                    else:
                        merged_input[in_edge.from_] = node_outputs[in_edge.from_]
                input_data: Any = merged_input
            else:
                edge = self._override_edge_for_key.get(key)
                if edge is None:
                    incoming_candidates = [
                        e
                        for e in spec.edges
                        if e.to == key.node_id
                        and e.back_edge is None
                        and (e.from_, e.to) not in self._disabled_edges
                    ]
                    edge = next(
                        (e for e in incoming_candidates if e.from_ in node_outputs),
                        incoming_candidates[0] if incoming_candidates else None,
                    )

                if edge is not None and not edge.input_mapping:
                    src_spec = next((n for n in spec.nodes if n.id == edge.from_), None)
                    if isinstance(src_spec, ConditionNode | ParallelNode):
                        parent_edge = next(
                            (
                                e
                                for e in spec.edges
                                if e.to == src_spec.id and e.back_edge is None and e.from_ in node_outputs
                            ),
                            None,
                        )
                        if parent_edge is not None:
                            edge = parent_edge

                try:
                    input_data = resolve_node_input(
                        edge=edge,
                        run_input=current_run.input,
                        node_outputs=node_outputs,
                    )
                except ResolutionError:
                    fallback_source = edge.from_ if edge else None
                    if edge and edge.back_edge:
                        cond_pred = next(
                            (e.from_ for e in spec.edges if e.to == edge.from_ and not e.back_edge),
                            None,
                        )
                        fallback_source = cond_pred or edge.from_

                    prev_out = node_outputs.get(fallback_source, {}) if fallback_source else {}
                    if isinstance(prev_out, Mapping):
                        fb_text = prev_out.get("feedback") or prev_out.get("summary") or str(prev_out)
                        input_data = {"feedback": fb_text, "review": prev_out}
                    else:
                        input_data = {"feedback": str(prev_out)}

                if (
                    isinstance(node_spec, OutputNode)
                    and node_spec.output_schema is None
                    and self._targeted_wave_nodes
                    and self._targeted_wave_iter == key.iteration
                ):
                    wave_summary = {
                        nid: latest_map[nid].output
                        for nid in sorted(self._targeted_wave_nodes)
                        if nid in latest_map and latest_map[nid].output is not None
                    }
                    if wave_summary:
                        input_data = (
                            wave_summary[next(iter(wave_summary))]
                            if len(wave_summary) == 1
                            else wave_summary
                        )

            targeted_meta = self._targeted_instructions.get(key)
            if targeted_meta is not None:
                base_d = dict(input_data) if isinstance(input_data, Mapping) else {"upstream": input_data}
                base_d.update(targeted_meta)
                input_data = base_d

            if (
                isinstance(node_spec, AgentNode)
                and isinstance(input_data, Mapping)
                and isinstance(current_run.input, Mapping)
            ):
                data_copy = dict(input_data)
                if "task" in current_run.input and "task" not in data_copy and "initial_task" not in data_copy:
                    data_copy["initial_task"] = current_run.input["task"]
                input_data = data_copy
        except Exception as err:
            error = StructuredError.create(
                code=ErrorCode.internal_error,
                message=f"Failed to resolve input for node '{key.node_id}': {err}",
            )
            await self._settle_node_failure(key, node_spec, attempt, error)
            return

        run_ws_dir = Path(current_run.workspace) if current_run.workspace else None

        effective_spec = spec
        if isinstance(node_spec, AgentNode) and key.node_id in self._granted_tools and self.mcp_manager is not None:
            extra_slugs = self._granted_tools[key.node_id]
            new_agents = []
            for ag in spec.agents:
                if ag.id == node_spec.agent_id:
                    cur_tools = {at.tool: at for at in ag.allowed_tools}
                    for slug in extra_slugs:
                        if slug not in cur_tools and slug in self.mcp_manager.recipes:
                            rec = self.mcp_manager.recipes[slug].recipe
                            cur_tools[slug] = AllowedTool(
                                tool=cast(SpecId, slug),
                                operations=tuple(rec.operations.keys()),
                            )
                    new_agents.append(ag.model_copy(update={"allowed_tools": tuple(cur_tools.values())}))
                else:
                    new_agents.append(ag)
            effective_spec = spec.model_copy(update={"agents": tuple(new_agents)})

        try:
            executor = create_node_executor(
                spec=effective_spec,
                node_spec=node_spec,
                adapter_factory=self.adapter_factory,
                storage=self.storage,
                id_generator=self.id_generator,
                clock=self.clock,
                schema_resolver=self._run_schema_resolver,
                mcp_manager=self.mcp_manager,
                run_id=self.run_id,
                workspace_dir=run_ws_dir,
            )
        except NodeExecutionError as nerr:
            await self._settle_node_failure(key, node_spec, attempt, nerr.error)
            return

        timeout_seconds = (
            float(node_spec.config.timeout_seconds)
            if isinstance(node_spec, AgentNode)
            else float(self.config.default_timeout_seconds)
        )

        try:
            async with asyncio.timeout(timeout_seconds) as cm:
                output = await executor.execute(key=key, attempt=attempt, input_data=input_data)

            if isinstance(node_spec, AgentNode) and isinstance(output, Mapping) and (
                output.get("needs_upstream_fix") or output.get("missing_upstream")
            ):
                stepped_back = await self._handle_agent_upstream_stepback(
                    key=key,
                    spec=spec,
                    output=output,
                    node_list=node_list,
                )
                if stepped_back:
                    return

            if isinstance(node_spec, OutputNode) and spec.interactive_review:
                handled = await self._handle_interactive_output_review(
                    key=key,
                    attempt=attempt,
                    spec=spec,
                    output=output,
                    node_list=node_list,
                )
                if handled == "routed":
                    return

            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.succeeded,
                actor=Actor.engine,
                output=_compact_oversized_output(output),
            )
            if isinstance(node_spec, MergeNode) and node_spec.strategy == MergeStrategy.first_success:
                await self._cancel_sibling_branches_for_first_success(key, spec)
            self._wake_event.set()
        except ApprovalRequiredError:
            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.approval_requested,
                actor=Actor.engine,
            )
            self._wake_event.set()
            return
        except TimeoutError as te:
            err = (
                StructuredError.create(
                    code=ErrorCode.node_timeout,
                    message=f"Node '{key.node_id}' timed out after {timeout_seconds}s",
                )
                if cm.expired()
                else StructuredError.create(
                    code=ErrorCode.llm_timeout,
                    message=f"LLM adapter network timeout: {te}",
                )
            )
            await self._settle_node_failure(key, node_spec, attempt, err)
        except NodeExecutionError as nerr:
            raw_retry = nerr.error.details.get("retry_after") if isinstance(nerr.error.details, Mapping) else None
            retry_after = (
                float(raw_retry)
                if isinstance(raw_retry, int | float) and not isinstance(raw_retry, bool)
                else None
            )
            await self._settle_node_failure(key, node_spec, attempt, nerr.error, retry_after=retry_after)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err = StructuredError.create(
                code=ErrorCode.internal_error,
                message=f"Node '{key.node_id}' failed with error: {exc}",
            )
            await self._settle_node_failure(key, node_spec, attempt, err)

    async def _handle_interactive_output_review(
        self,
        *,
        key: NodeKey,
        attempt: int,
        spec: PipelineSpec,
        output: Any,
        node_list: list[NodeExecution],
    ) -> str:
        resolution = await self._load_node_approval_resolution(key, attempt)
        latest_map = _latest_nodes_map(node_list)

        if resolution is None:
            call_id = f"call_final_review_{str(self.run_id)[:8]}_{key.iteration}_{attempt}"
            cp_payload_id = self.id_generator.payload_id()
            now_req = self.clock.now()

            available_nodes = [
                {
                    "id": n.id,
                    "type": n.type,
                    "status": latest_map[n.id].status.value if n.id in latest_map else "pending",
                }
                for n in spec.nodes
                if n.type in ("agent", "validator")
            ]

            compact_output_preview = json.dumps(output, ensure_ascii=False)[:1200] if output is not None else ""
            full_args = {
                "review_stage": True,
                "pipeline_id": str(spec.pipeline.id),
                "wave_iteration": key.iteration,
                "available_nodes": available_nodes,
                "output_preview": compact_output_preview,
                "output": output,
            }
            compact_event_args = {
                "review_stage": True,
                "pipeline_id": str(spec.pipeline.id),
                "wave_iteration": key.iteration,
                "available_nodes_count": len(available_nodes),
            }

            def _write_cp(tx) -> None:
                payloads_repo.insert_payload(
                    tx.conn,
                    PayloadRecord(
                        payload_id=cp_payload_id,
                        run_id=self.run_id,
                        kind=PayloadKind.tool_args,
                        content=redact_json_data({
                            "type": "final_review_checkpoint",
                            "iteration": key.iteration,
                            "arguments": full_args,
                        }),
                        created_at=now_req,
                        expires_at=now_req + timedelta(days=30),
                    ),
                )
                events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.approval_requested,
                        run_id=self.run_id,
                        node_id=key.node_id,
                        iteration=key.iteration,
                        attempt=attempt,
                        payload_id=cp_payload_id,
                        data=redact_json_data({
                            "call_id": call_id,
                            "tool": "runtime",
                            "operation": "final_review",
                            "effect": "destructive",
                            "arguments_in_payload": True,
                            "meta": compact_event_args,
                        }),
                    ),
                    now_req,
                )

            await self.storage.write(_write_cp)
            raise ApprovalRequiredError(
                call_id=call_id,
                tool="runtime",
                operation="final_review",
                effect=ToolEffect.destructive,
                arguments=compact_event_args,
                checkpoint_payload_id=cp_payload_id,
            )

        mod_args = resolution.get("modified_args") if isinstance(resolution.get("modified_args"), Mapping) else {}
        feedback = str(resolution.get("feedback") or "").strip()
        raw_explicit_targets = mod_args.get("target_nodes")
        explicit_targets = (
            [str(x).strip() for x in raw_explicit_targets if str(x).strip()]
            if isinstance(raw_explicit_targets, list)
            else []
        )

        is_finish = bool(mod_args.get("finish")) or (
            not explicit_targets
            and (not feedback or feedback.lower() in ("ok", "approve", "approved", "done", "lgtm", "finish", "все ок", "ок"))
        )
        if is_finish:
            self._targeted_wave_nodes.clear()
            self._targeted_wave_iter = None
            return "finished"

        valid_node_ids = {n.id for n in spec.nodes if n.type in ("agent", "validator")}
        chosen_explicit = [nid for nid in explicit_targets if nid in valid_node_ids]
        current_run = await self.storage.read(lambda c: runs.get_run(c, self.run_id))
        ws_dir = Path(current_run.workspace) if current_run and current_run.workspace else None

        new_skills_to_save: tuple[SkillProposal, ...] = ()
        new_grants_to_apply: tuple[ToolGrant, ...] = ()

        if chosen_explicit:
            targets = tuple(
                RoutingTarget(node_id=cast(SpecId, nid), instructions=feedback)
                for nid in dict.fromkeys(chosen_explicit)
            )
            reasoning = f"User explicitly routed feedback to: {', '.join(t.node_id for t in targets)}"
        else:
            avail_tools = sorted(self.mcp_manager.recipes.keys()) if self.mcp_manager else []
            plan = await route_feedback_to_nodes(
                spec=spec,
                run_id=self.run_id,
                review_key=key,
                user_feedback=feedback,
                node_map=latest_map,
                adapter_factory=self.adapter_factory,
                storage=self.storage,
                id_generator=self.id_generator,
                workspace_dir=ws_dir,
                available_mcp_tools=avail_tools,
            )
            targets = plan.targets
            reasoning = plan.reasoning
            new_skills_to_save = plan.new_skills
            new_grants_to_apply = plan.grant_tools

        for sk in new_skills_to_save:
            if ws_dir is not None:
                try:
                    sk_dir = ws_dir / ".agent_memory" / "skills"
                    sk_dir.mkdir(parents=True, exist_ok=True)
                    (sk_dir / f"{sk.slug}.md").write_text(
                        f"# {sk.title}\n\n{sk.content}\n",
                        encoding="utf-8",
                    )
                except OSError:
                    pass
            await self.storage.write(
                lambda tx, s=sk: memory_repo.upsert_skill(
                    tx.conn,
                    skill_id=f"skill_{self.id_generator.payload_id()}",
                    slug=str(s.slug),
                    title=s.title,
                    content=s.content,
                    now=self.clock.now(),
                    workspace=ws_dir,
                    profile=s.profile,
                    source_run_id=str(self.run_id),
                )
            )

        for gr in new_grants_to_apply:
            self._granted_tools.setdefault(str(gr.node_id), set()).update(str(t) for t in gr.tools)

        next_iter = max(n.key.iteration for n in node_list) + 1
        target_ids = list(dict.fromkeys(t.node_id for t in targets))

        target_set = set(target_ids)
        self._disabled_edges = {pair for pair in self._disabled_edges if pair[1] not in target_set}

        self._targeted_wave_iter = next_iter
        self._targeted_wave_nodes = set(target_ids)
        for t in targets:
            prev_n = latest_map.get(t.node_id)
            self._targeted_instructions[NodeKey.of(self.run_id, t.node_id, next_iter)] = {
                "user_feedback": feedback,
                "principal_instructions": t.instructions,
                "feedback": t.instructions,
                "previous_output": prev_n.output if prev_n else None,
            }

        row_ids = list(dict.fromkeys([*target_ids, key.node_id]))
        await create_iteration_rows(
            self.storage,
            self.run_id,
            row_ids,
            next_iter,
            now=self.clock.now(),
        )
        await apply_node_transition(
            storage=self.storage,
            key=key,
            trigger=NodeTrigger.succeeded,
            actor=Actor.engine,
            output=_compact_oversized_output({
                "status": "feedback_routed",
                "wave_iteration": next_iter,
                "feedback": feedback[:500],
                "reasoning": reasoning[:500],
                "targets": [{"node_id": str(t.node_id), "instructions": t.instructions[:500]} for t in targets],
                "granted_tools": {k: sorted(v) for k, v in self._granted_tools.items()},
                "created_skills": [str(s.slug) for s in new_skills_to_save],
            }),
        )
        self._wake_event.set()
        return "routed"

    async def _settle_node_failure(
        self,
        key: NodeKey,
        node_spec: BaseNode,
        attempt: int,
        error: StructuredError,
        retry_after: float | None = None,
    ) -> None:
        retry_policy = getattr(node_spec, "retry", None)
        decision = calculate_retry(
            retry_policy,
            attempt,
            error,
            self.clock.now(),
            retry_after=retry_after,
        )
        if decision.should_retry:
            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.retryable_error,
                actor=Actor.engine,
                error=error,
                retry_at=decision.retry_at,
            )
        else:
            await apply_node_transition(
                storage=self.storage,
                key=key,
                trigger=NodeTrigger.fatal_error,
                actor=Actor.engine,
                error=error,
            )

    async def _terminate_run(
        self,
        trigger: RunTrigger,
        actor: Actor,
        *,
        error: StructuredError | None = None,
    ) -> Run:
        await self._stop_tasks()
        now = self.clock.now()

        has_indeterminate = await cancel_non_terminal_nodes(self.storage, self.run_id, actor, now)

        effective_trigger = (
            RunTrigger.approval_requested
            if has_indeterminate
            else trigger
        )

        await apply_run_transition(
            self.storage,
            self.run_id,
            effective_trigger,
            actor,
            now=now,
            error=error,
        )
        final_run, _ = await self._read_snapshot()
        return final_run
