from agent_runtime.common.ids import RunId
from agent_runtime.contracts.events import Actor
from agent_runtime.contracts.states import (
    NodeStatus,
    RunStatus,
    RunTrigger,
    is_terminal_node_status,
    is_terminal_run_status,
)
from agent_runtime.storage.database import Storage
from agent_runtime.storage.errors import NotFound
from agent_runtime.storage.repositories import nodes, runs
from agent_runtime.storage.transitions import apply_run_transition

_ADVANCING_NODE_STATUSES: frozenset[NodeStatus] = frozenset({
    NodeStatus.ready,
    NodeStatus.running,
    NodeStatus.retry_wait,
})

_BLOCKING_NODE_STATUSES: frozenset[NodeStatus] = frozenset({
    NodeStatus.indeterminate,
    NodeStatus.waiting_for_approval,
})


async def reevaluate_run(storage: Storage, run_id: RunId) -> RunStatus:
    current_run = await storage.read(lambda conn: runs.get_run(conn, run_id))
    if current_run is None:
        raise NotFound(f"Run '{run_id}' not found")
    if is_terminal_run_status(current_run.status):
        return current_run.status

    run_nodes = await storage.read(lambda conn: nodes.list_nodes(conn, run_id))

    if any(n.status == NodeStatus.recovering for n in run_nodes):
        return current_run.status

    has_advancing = any(n.status in _ADVANCING_NODE_STATUSES for n in run_nodes)
    has_blocking = any(n.status in _BLOCKING_NODE_STATUSES for n in run_nodes)
    has_pending = any(n.status == NodeStatus.pending for n in run_nodes)
    all_terminal = len(run_nodes) > 0 and all(is_terminal_node_status(n.status) for n in run_nodes)

    if has_advancing:
        if current_run.status == RunStatus.recovering:
            await apply_run_transition(storage, run_id, RunTrigger.recovery_resolved, Actor.recovery)
            return RunStatus.running
        elif current_run.status == RunStatus.waiting_for_approval:
            await apply_run_transition(storage, run_id, RunTrigger.approved, Actor.engine)
            return RunStatus.running

    elif has_blocking:
        if current_run.status in (RunStatus.recovering, RunStatus.running):
            await apply_run_transition(storage, run_id, RunTrigger.approval_requested, Actor.recovery)
            return RunStatus.waiting_for_approval

    else:
        if current_run.status == RunStatus.recovering and (has_pending or all_terminal):
            await apply_run_transition(storage, run_id, RunTrigger.recovery_resolved, Actor.recovery)
            return RunStatus.running
        elif current_run.status == RunStatus.waiting_for_approval and (has_pending or all_terminal):
            await apply_run_transition(storage, run_id, RunTrigger.approved, Actor.engine)
            return RunStatus.running

    return current_run.status