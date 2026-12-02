import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.base import JsonData, SpecId
from agent_runtime.contracts.errors import StructuredError
from agent_runtime.contracts.events import Actor, EventDraft, EventType
from agent_runtime.contracts.pipeline import (
    PipelineSpec,
    canonical_json,
    compute_spec_hash,
)
from agent_runtime.contracts.runtime import NodeExecution, NodeKey, Run
from agent_runtime.contracts.states import NodeStatus, NodeTrigger, RunStatus, RunTrigger
from agent_runtime.state_machine.planner import (
    NodePlan,
    NodeSnapshot,
    RunPlan,
    RunSnapshot,
    plan_node_transition,
    plan_run_transition,
)
from agent_runtime.storage.database import Storage
from agent_runtime.storage.errors import ConcurrentModification, NotFound
from agent_runtime.storage.repositories import events, nodes, runs, tool_calls
from agent_runtime.storage.writer import TransactionContext, WriterThread

StorageTarget = Storage | WriterThread


async def create_run(
    storage: StorageTarget,
    run: Run,
    spec: PipelineSpec,
    now: datetime | None = None,
    *,
    schemas_snapshot: Mapping[str, Any] | None = None,
) -> Run:
    spec_str = canonical_json(spec)
    expected_spec_hash = compute_spec_hash(spec_str)
    if run.spec_hash != expected_spec_hash:
        raise ValueError(
            f"Spec hash mismatch: run.spec_hash '{run.spec_hash}' != computed hash '{expected_spec_hash}'"
        )

    schemas_str = (
        json.dumps(dict(schemas_snapshot), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if schemas_snapshot
        else "{}"
    )

    def _job(tx: TransactionContext) -> Run:
        ts = now or tx.now
        runs.insert_run(tx.conn, run, spec_json=spec_str, schemas_json=schemas_str)

        events.insert_event(
            tx.conn,
            EventDraft(type=EventType.run_created, run_id=run.run_id),
            ts,
        )

        for node_spec in spec.nodes:
            key = NodeKey.of(run.run_id, node_spec.id, 1)
            node_exec = NodeExecution(key=key, status=NodeStatus.pending, attempt=1)
            nodes.insert_node_execution(tx.conn, node_exec)

            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.node_created,
                    run_id=run.run_id,
                    node_id=node_spec.id,
                    iteration=1,
                    attempt=1,
                ),
                ts,
            )
        return run

    return await storage.write(_job)


async def apply_node_transition(
    storage: StorageTarget,
    key: NodeKey,
    trigger: NodeTrigger,
    actor: Actor,
    now: datetime | None = None,
    *,
    error: StructuredError | None = None,
    retry_at: datetime | None = None,
    output: JsonData = None,
    output_artifact: ArtifactId | None = None,
) -> NodePlan:
    def _job(tx: TransactionContext) -> NodePlan:
        ts = now or tx.now
        current_node = nodes.get_node(tx.conn, key)
        if current_node is None:
            raise NotFound(f"Node execution {key} not found")

        open_calls = tool_calls.open_tool_calls_for_node(tx.conn, key)
        open_call_ids = tuple(call.call_id for call in open_calls)

        has_completed_mutations = tool_calls.has_completed_mutations(
            tx.conn, key, current_node.attempt
        )

        snapshot = NodeSnapshot(
            key=key,
            status=current_node.status,
            attempt=current_node.attempt,
            has_open_intent=bool(open_call_ids),
            has_completed_mutations=has_completed_mutations,
            open_call_ids=open_call_ids,
            started_at=current_node.started_at,
        )

        plan = plan_node_transition(
            snapshot,
            trigger,
            actor,
            ts,
            error=error,
            retry_at=retry_at,
            output=output,
            output_artifact=output_artifact,
        )

        updated = nodes.update_node_status(
            tx.conn,
            key,
            expected_status=snapshot.status,
            expected_attempt=snapshot.attempt,
            update=plan.update,
        )
        if not updated:
            latest = nodes.get_node(tx.conn, key)
            if not latest:
                raise NotFound(f"Node execution {key} not found")
            raise ConcurrentModification(
                f"Node {key} status changed concurrently from ('{snapshot.status.value}', attempt {snapshot.attempt}) "
                f"to ('{latest.status.value}', attempt {latest.attempt})"
            )

        if plan.abandoned_intents:
            tool_calls.abandon_tool_calls(tx.conn, plan.abandoned_intents, ts)

        events.insert_event(tx.conn, plan.event, ts)
        return plan

    return await storage.write(_job)


async def apply_run_transition(
    storage: StorageTarget,
    run_id: RunId,
    trigger: RunTrigger,
    actor: Actor,
    now: datetime | None = None,
    *,
    error: StructuredError | None = None,
) -> RunPlan:
    def _job(tx: TransactionContext) -> RunPlan:
        ts = now or tx.now
        current_run = runs.get_run(tx.conn, run_id)
        if current_run is None:
            raise NotFound(f"Run {run_id} not found")

        snapshot = RunSnapshot(
            run_id=run_id,
            status=current_run.status,
            created_at=current_run.created_at,
            started_at=current_run.started_at,
        )

        plan = plan_run_transition(snapshot, trigger, actor, ts, error=error)

        updated = runs.update_run_status(tx.conn, run_id, snapshot.status, plan.update)
        if not updated:
            latest = runs.get_run(tx.conn, run_id)
            if not latest:
                raise NotFound(f"Run {run_id} not found")
            raise ConcurrentModification(
                f"Run {run_id} status changed concurrently from '{snapshot.status.value}' to '{latest.status.value}'"
            )

        events.insert_event(tx.conn, plan.event, ts)
        return plan

    return await storage.write(_job)


async def create_iteration_rows(
    storage: StorageTarget,
    run_id: RunId,
    node_ids: list[SpecId],
    iteration: int,
    now: datetime | None = None,
) -> None:
    def _job(tx: TransactionContext) -> None:
        ts = now or tx.now
        for node_id in node_ids:
            key = NodeKey.of(run_id, node_id, iteration)
            nodes.insert_node_execution(
                tx.conn,
                NodeExecution(key=key, status=NodeStatus.pending, attempt=1),
            )
            events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.node_created,
                    run_id=run_id,
                    node_id=node_id,
                    iteration=iteration,
                    attempt=1,
                ),
                ts,
            )

    await storage.write(_job)