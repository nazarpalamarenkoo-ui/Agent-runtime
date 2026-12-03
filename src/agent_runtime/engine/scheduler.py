from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from agent_runtime.contracts.nodes import MergeNode, MergeStrategy
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.states import NodeStatus, NodeTrigger


@dataclass(frozen=True, slots=True)
class ScheduleAction:
    node_id: str
    trigger: NodeTrigger


def get_schedulable_triggers(
    spec: PipelineSpec,
    node_statuses: Mapping[str, NodeStatus],
    *,
    retry_at_times: Mapping[str, datetime | None] | None = None,
    now: datetime | None = None,
    disabled_forward_edges: frozenset[tuple[str, str]] = frozenset(),
    blocked_node_ids: frozenset[str] = frozenset(),
    override_ready_nodes: frozenset[str] = frozenset(),
) -> list[ScheduleAction]:
    """Computes ready node triggers from active edges, merge strategies, and retry timers."""
    all_forward_preds: dict[str, list[str]] = {node.id: [] for node in spec.nodes}
    active_forward_preds: dict[str, list[str]] = {node.id: [] for node in spec.nodes}

    for edge in spec.edges:
        if edge.back_edge is None and edge.to in all_forward_preds:
            all_forward_preds[edge.to].append(edge.from_)
            if (edge.from_, edge.to) not in disabled_forward_edges:
                active_forward_preds[edge.to].append(edge.from_)

    actions: list[ScheduleAction] = []

    for node in spec.nodes:
        nid = node.id
        status = node_statuses.get(nid, NodeStatus.pending)

        if status in (NodeStatus.succeeded, NodeStatus.failed, NodeStatus.skipped, NodeStatus.cancelled):
            continue

        if nid in blocked_node_ids:
            continue

        if status == NodeStatus.pending:
            if nid in override_ready_nodes:
                actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.dependencies_satisfied))
                continue

            total_preds = all_forward_preds[nid]
            if len(total_preds) == 0:
                actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.dependencies_satisfied))
                continue

            active_preds = active_forward_preds[nid]
            if len(active_preds) == 0:
                actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.branch_not_selected))
                continue

            pred_statuses = [node_statuses.get(p, NodeStatus.pending) for p in active_preds]

            if isinstance(node, MergeNode) and node.strategy == MergeStrategy.first_success:
                if any(ps == NodeStatus.succeeded for ps in pred_statuses):
                    actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.dependencies_satisfied))
                    continue
                if all(ps == NodeStatus.skipped for ps in pred_statuses):
                    actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.predecessor_skipped))
                    continue

            if all(ps in (NodeStatus.succeeded, NodeStatus.skipped) for ps in pred_statuses):
                if all(ps == NodeStatus.skipped for ps in pred_statuses):
                    actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.predecessor_skipped))
                elif len(total_preds) == 1 and pred_statuses[0] == NodeStatus.skipped:
                    actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.predecessor_skipped))
                elif any(ps == NodeStatus.succeeded for ps in pred_statuses):
                    actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.dependencies_satisfied))

        elif status == NodeStatus.retry_wait:
            if retry_at_times is not None and now is not None:
                retry_at = retry_at_times.get(nid)
                if retry_at is not None and retry_at <= now:
                    actions.append(ScheduleAction(node_id=nid, trigger=NodeTrigger.retry_wait_elapsed))

    return actions