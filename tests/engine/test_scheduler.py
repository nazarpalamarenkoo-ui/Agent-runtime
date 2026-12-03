from hypothesis import given
from hypothesis import strategies as st
from typing import Any
from agent_runtime.contracts.edges import EdgeSpec
from agent_runtime.contracts.nodes import AgentNode, InputNode, OutputNode, SchemaRef
from agent_runtime.contracts.pipeline import PipelineMeta, PipelineSpec
from agent_runtime.contracts.states import NodeStatus, NodeTrigger
from agent_runtime.engine.scheduler import get_schedulable_triggers


def build_pipeline_spec(num_intermediate: int) -> PipelineSpec:
    nodes: list[Any] = [InputNode(id="in_0", type="input")]
    for i in range(1, num_intermediate + 1):
        nodes.append(
            AgentNode(
                id=f"agent_{i}",
                type="agent",
                agent_id="test_agent",
                output_schema=SchemaRef.model_validate({"$ref": "schema.json"}),
            )
        )
    nodes.append(OutputNode(id=f"out_{num_intermediate + 1}", type="output"))

    edges = []
    for i in range(len(nodes) - 1):
        edges.append(EdgeSpec.model_validate({"from": nodes[i].id, "to": nodes[i + 1].id}))

    return PipelineSpec(
        schema_version=1,
        pipeline=PipelineMeta(id="pipe_test", name="Test Pipeline", version=1),
        nodes=tuple(nodes),
        edges=tuple(edges),
    )

all_statuses = list(NodeStatus)


@given(st.integers(min_value=1, max_value=5), st.lists(st.sampled_from(all_statuses), min_size=7, max_size=7))
def test_scheduler_invariants(num_intermediate: int, status_samples: list[NodeStatus]) -> None:
    spec = build_pipeline_spec(num_intermediate)
    node_ids = [n.id for n in spec.nodes]
    statuses = {node_ids[i]: status_samples[i % len(status_samples)] for i in range(len(node_ids))}

    actions = get_schedulable_triggers(spec, statuses)
    action_map = {a.node_id: a.trigger for a in actions}

    for edge in spec.edges:
        target = edge.to
        source = edge.from_
        source_status = statuses.get(source, NodeStatus.pending)
        target_status = statuses.get(target, NodeStatus.pending)

        # Invariant 1: Pending target never gets dependencies_satisfied if predecessor is not succeeded
        if target_status == NodeStatus.pending and source_status != NodeStatus.succeeded:
            assert action_map.get(target) != NodeTrigger.dependencies_satisfied

        # Invariant 2: If predecessor was skipped, pending target gets predecessor_skipped
        if target_status == NodeStatus.pending and source_status == NodeStatus.skipped:
            assert action_map.get(target) == NodeTrigger.predecessor_skipped


def test_scheduler_skip_propagation() -> None:
    spec = build_pipeline_spec(3)
    statuses = {
        "in_0": NodeStatus.skipped,
        "agent_1": NodeStatus.pending,
        "agent_2": NodeStatus.pending,
        "agent_3": NodeStatus.pending,
        "out_4": NodeStatus.pending,
    }

    step1 = get_schedulable_triggers(spec, statuses)
    assert len(step1) == 1
    assert step1[0].node_id == "agent_1"
    assert step1[0].trigger == NodeTrigger.predecessor_skipped

    statuses["agent_1"] = NodeStatus.skipped
    step2 = get_schedulable_triggers(spec, statuses)
    assert len(step2) == 1
    assert step2[0].node_id == "agent_2"
    assert step2[0].trigger == NodeTrigger.predecessor_skipped