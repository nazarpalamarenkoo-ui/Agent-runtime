from dataclasses import dataclass

from agent_runtime.common.ids import RunId
from agent_runtime.contracts.events import Actor
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.contracts.states import NodeTrigger, RunStatus, RunTrigger
from agent_runtime.recovery.reevaluate import reevaluate_run
from agent_runtime.recovery.scan import RecoveryScanReport, scan_for_recovery
from agent_runtime.storage.database import Storage
from agent_runtime.storage.transitions import (
    apply_node_transition,
    apply_run_transition,
)


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    runs_to_recovering: tuple[RunId, ...]
    runs_resumed_running: tuple[RunId, ...]
    nodes_recovered_to_ready: tuple[NodeKey, ...]
    nodes_marked_indeterminate: tuple[NodeKey, ...]


async def reconcile_on_startup(storage: Storage) -> ReconciliationReport:
    scan: RecoveryScanReport = await scan_for_recovery(storage)

    runs_to_recovering: list[RunId] = []
    runs_resumed: list[RunId] = []
    nodes_to_ready: list[NodeKey] = []
    nodes_to_indeterminate: list[NodeKey] = []

    # 1. Transition all running runs to recovering
    for run in scan.running_runs:
        await apply_run_transition(
            storage,
            run.run_id,
            RunTrigger.crash_detected,
            Actor.recovery,
        )
        runs_to_recovering.append(run.run_id)

    # 2. Recover all running and recovering nodes
    for item in scan.running_nodes:
        key = item.execution.key

        if item.is_already_recovering:
            await apply_node_transition(
                storage,
                key,
                NodeTrigger.recovery_resolved,
                Actor.recovery,
            )
            nodes_to_ready.append(key)
        elif item.requires_indeterminate:
            await apply_node_transition(
                storage,
                key,
                NodeTrigger.crash_with_intent,
                Actor.recovery,
            )
            nodes_to_indeterminate.append(key)
        else:
            await apply_node_transition(
                storage,
                key,
                NodeTrigger.crash_no_intent,
                Actor.recovery,
            )
            await apply_node_transition(
                storage,
                key,
                NodeTrigger.recovery_resolved,
                Actor.recovery,
            )
            nodes_to_ready.append(key)

    all_recovering_run_ids = sorted(
        set(runs_to_recovering) | {r.run_id for r in scan.recovering_runs}
    )

    for run_id in all_recovering_run_ids:
        new_status = await reevaluate_run(storage, run_id)
        if new_status == RunStatus.running:
            runs_resumed.append(run_id)

    return ReconciliationReport(
        runs_to_recovering=tuple(runs_to_recovering),
        runs_resumed_running=tuple(runs_resumed),
        nodes_recovered_to_ready=tuple(nodes_to_ready),
        nodes_marked_indeterminate=tuple(nodes_to_indeterminate),
    )