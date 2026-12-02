from agent_runtime.contracts.nodes import AgentNode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.validation.issues import Issue, IssueCode, error, warning


def check_references(spec: PipelineSpec) -> list[Issue]:
    issues: list[Issue] = []
    node_ids = {n.id for n in spec.nodes}
    agent_ids = {a.id for a in spec.agents}
    profile_ids = set(spec.llm_profiles)

    for i, edge in enumerate(spec.edges):
        if edge.from_ not in node_ids:
            issues.append(error(IssueCode.unknown_node, ("edges", i, "from"),
                                f"Edge references unknown node '{edge.from_}'"))
        if edge.to not in node_ids:
            issues.append(error(IssueCode.unknown_node, ("edges", i, "to"),
                                f"Edge references unknown node '{edge.to}'"))
        if (
            edge.back_edge is not None
            and edge.back_edge.fallback_node is not None
            and edge.back_edge.fallback_node not in node_ids
        ):
            issues.append(error(IssueCode.unknown_node, ("edges", i, "back_edge", "fallback_node"),
                                f"fallback_node references unknown node '{edge.back_edge.fallback_node}'"))

    used_agents: set[str] = set()
    for i, node in enumerate(spec.nodes):
        if isinstance(node, AgentNode):
            used_agents.add(node.agent_id)
            if node.agent_id not in agent_ids:
                issues.append(error(IssueCode.unknown_agent, ("nodes", i, "agent_id"),
                                    f"Node '{node.id}' references unknown agent '{node.agent_id}'"))

    if spec.default_llm_profile is not None and spec.default_llm_profile not in profile_ids:
        issues.append(error(IssueCode.unknown_llm_profile, ("default_llm_profile",),
                            f"default_llm_profile references unknown profile '{spec.default_llm_profile}'"))

    for i, agent in enumerate(spec.agents):
        if agent.llm_profile is not None and agent.llm_profile not in profile_ids:
            issues.append(error(IssueCode.unknown_llm_profile, ("agents", i, "llm_profile"),
                                f"Agent '{agent.id}' references unknown profile '{agent.llm_profile}'"))
        for fb_idx, fb_prof in enumerate(agent.fallback_llm_profiles):
            if fb_prof not in profile_ids:
                issues.append(error(
                    IssueCode.unknown_llm_profile,
                    ("agents", i, "fallback_llm_profiles", fb_idx),
                    f"Agent '{agent.id}' fallback_llm_profiles references unknown profile '{fb_prof}'",
                ))
                
        if spec.effective_llm_profile_id(agent) is None:
            issues.append(error(IssueCode.agent_without_llm_profile, ("agents", i),
                                f"Agent '{agent.id}' has no effective LLM profile: "
                                "neither its own llm_profile nor default_llm_profile is set"))
        if agent.id not in used_agents:
            issues.append(warning(IssueCode.unused_agent, ("agents", i),
                                  f"Agent '{agent.id}' is not used by any node"))
    return issues
