import json
import sqlite3
from dataclasses import dataclass

from agent_runtime.common.ids import RunId
from agent_runtime.contracts.events import Actor, RunTransitionData
from agent_runtime.contracts.runtime import NodeExecution, Run
from agent_runtime.contracts.states import NodeStatus, RunStatus, RunTrigger
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import nodes, runs, tool_calls


@dataclass(frozen=True, slots=True)
class NodeScanResult:
    execution: NodeExecution
    has_open_intent: bool
    has_completed_mutations: bool

    @property
    def requires_indeterminate(self) -> bool:
        if self.execution.status == NodeStatus.recovering:
            return False
        return self.has_open_intent or self.has_completed_mutations

    @property
    def is_already_recovering(self) -> bool:
        return self.execution.status == NodeStatus.recovering


@dataclass(frozen=True, slots=True)
class RecoveryScanReport:
    running_runs: tuple[Run, ...]
    recovering_runs: tuple[Run, ...]
    running_nodes: tuple[NodeScanResult, ...]


async def scan_for_recovery(storage: Storage) -> RecoveryScanReport:

    def _query(conn: sqlite3.Connection) -> RecoveryScanReport:
        # 1. Scan running and recovering nodes
        unresolved_execs = nodes.find_nodes_for_recovery(conn)
        scanned_nodes: list[NodeScanResult] = []
        runs_with_active_nodes: set[RunId] = set()

        for n in unresolved_execs:
            runs_with_active_nodes.add(n.key.run_id)
            open_intents = tool_calls.open_tool_calls_for_node(conn, n.key)
            has_open_intent = len(open_intents) > 0
            has_completed_mutations = tool_calls.has_completed_mutations(conn, n.key, n.attempt)

            scanned_nodes.append(
                NodeScanResult(
                    execution=n,
                    has_open_intent=has_open_intent,
                    has_completed_mutations=has_completed_mutations,
                )
            )
            
        non_terminal_runs = runs.list_runs_by_status(
            conn, [RunStatus.running, RunStatus.recovering]
        )
        running_runs: list[Run] = []
        recovering_runs: list[Run] = []

        for run in non_terminal_runs:
            r_id = run.run_id
            if run.status == RunStatus.running:
                if r_id not in runs_with_active_nodes:
                    ev_cursor = conn.execute(
                        """
                        SELECT type, data FROM events
                        WHERE run_id = ? AND type = 'run.transition'
                        ORDER BY seq DESC LIMIT 1;
                        """,
                        (r_id,),
                    )
                    last_ev = ev_cursor.fetchone()
                    if last_ev:
                        data = json.loads(last_ev[1])
                        if (
                            data.get("trigger") == RunTrigger.recovery_resolved.value
                            and data.get("actor") == Actor.recovery.value
                        ):
                            continue

                running_runs.append(run)
            else:
                recovering_runs.append(run)

        return RecoveryScanReport(
            running_runs=tuple(running_runs),
            recovering_runs=tuple(recovering_runs),
            running_nodes=tuple(scanned_nodes),
        )

    return await storage.read(_query)