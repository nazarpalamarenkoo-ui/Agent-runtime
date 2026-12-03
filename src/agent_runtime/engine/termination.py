from datetime import datetime
import logging

from agent_runtime.common.ids import RunId
from agent_runtime.contracts.events import Actor
from agent_runtime.contracts.states import NodeStatus, NodeTrigger, is_terminal_node_status
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import nodes, tool_calls
from agent_runtime.storage.transitions import apply_node_transition

logger = logging.getLogger(__name__)


async def cancel_non_terminal_nodes(
    storage: Storage,
    run_id: RunId,
    actor: Actor,
    now: datetime,
) -> bool:
    run_nodes = await storage.read(lambda conn: nodes.list_nodes(conn, run_id))
    has_indeterminate = False

    for n in run_nodes:
        if not is_terminal_node_status(n.status):
            open_calls = await storage.read(lambda conn: tool_calls.open_tool_calls_for_node(conn, n.key))
            if len(open_calls) > 0 or n.status == NodeStatus.indeterminate:
                node_trigger = NodeTrigger.outcome_unknown if n.status != NodeStatus.indeterminate else None
                has_indeterminate = True
            else:
                node_trigger = NodeTrigger.cancel_requested

            if node_trigger is not None:
                try:
                    await apply_node_transition(storage, n.key, node_trigger, actor, now=now)
                except Exception as exc:
                    logger.error("Failed terminating node %s: %s", n.key, exc)

    return has_indeterminate