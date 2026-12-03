import pytest
from pathlib import Path

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.edges import BackEdgeAction, Predicate, PredicateOp
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.contracts.states import NodeStatus, RunStatus
from agent_runtime.engine.engine import Engine
from agent_runtime.engine.predicates import evaluate_predicate
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import edges as edges_repo
from agent_runtime.storage.repositories import nodes as nodes_repo
from agent_runtime.validation.schema_resolver import SnapshotSchemaResolver

SCHEMAS = {
    "schemas/dev.json": {
        "type": "object",
        "properties": {"code": {"type": "string"}, "iter": {"type": "integer"}},
        "required": ["code"],
    },
    "schemas/review.json": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string"},
            "score": {"type": "number"},
            "feedback": {"type": "string"},
        },
        "required": ["verdict", "score"],
    },
}


def test_evaluate_predicate_all_operators():
    outputs = {
        "rev": {
            "verdict": "pass",
            "score": 85,
            "tags": ["clean", "tested"],
            "summary": "All checks passed",
        }
    }

    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.verdict", "op": "eq", "value": "pass"}),
        node_outputs=outputs,
    )
    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.verdict", "op": "ne", "value": "fail"}),
        node_outputs=outputs,
    )
    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.score", "op": "gte", "value": 80}),
        node_outputs=outputs,
    )
    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.score", "op": "lt", "value": 90}),
        node_outputs=outputs,
    )
    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.verdict", "op": "in", "value": ["pass", "warn"]}),
        node_outputs=outputs,
    )
    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.tags", "op": "contains", "value": "tested"}),
        node_outputs=outputs,
    )
    assert evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.summary", "op": "exists"}),
        node_outputs=outputs,
    )
    # Missing field safely evaluates to False
    assert not evaluate_predicate(
        Predicate.model_validate({"field": "nodes.rev.output.missing_field", "op": "eq", "value": 1}),
        node_outputs=outputs,
    )


def _build_review_loop_spec(
    max_traversals: int = 2,
    on_exhausted: str = "fail",
    with_fallback: bool = False,
) -> PipelineSpec:
    nodes_list = [
        {"id": "inp", "type": "input"},
        {
            "id": "developer",
            "type": "agent",
            "agent_id": "dev_ag",
            "output_schema": {"$ref": "schemas/dev.json"},
        },
        {
            "id": "validator",
            "type": "validator",
            "output_schema": {"$ref": "schemas/dev.json"},
        },
        {
            "id": "reviewer",
            "type": "agent",
            "agent_id": "rev_ag",
            "output_schema": {"$ref": "schemas/review.json"},
        },
        {"id": "check_verdict", "type": "condition"},
        {"id": "out", "type": "output"},
    ]
    if with_fallback:
        nodes_list.append({
            "id": "fallback_handler",
            "type": "agent",
            "agent_id": "dev_ag",
            "output_schema": {"$ref": "schemas/dev.json"},
        })

    back_edge_cfg: dict = {
        "max_traversals": max_traversals,
        "on_exhausted": on_exhausted,
    }
    if with_fallback:
        back_edge_cfg["fallback_node"] = "fallback_handler"

    edges_list = [
        {"from": "inp", "to": "developer"},
        {"from": "developer", "to": "validator"},
        {"from": "validator", "to": "reviewer"},
        {"from": "reviewer", "to": "check_verdict"},
        {
            "from": "check_verdict",
            "to": "out",
            "condition": {
                "field": "nodes.reviewer.output.verdict",
                "op": "eq",
                "value": "pass",
            },
            "input_mapping": [{"to": "final_code", "from": "nodes.developer.output.code"}],
        },
        {
            "from": "check_verdict",
            "to": "developer",
            "is_default": True,
            "back_edge": back_edge_cfg,
            "input_mapping": [{"to": "feedback", "from": "nodes.reviewer.output.feedback"}],
        },
    ]
    if with_fallback:
        edges_list.append({
            "from": "check_verdict",
            "to": "fallback_handler",
            "condition": {
                "field": "nodes.reviewer.output.verdict",
                "op": "eq",
                "value": "never_match_directly",
            },
        })
        edges_list.append({"from": "fallback_handler", "to": "out"})

    return PipelineSpec.model_validate({
        "schema_version": 1,
        "pipeline": {"id": "review_loop", "name": "Dev Review Loop", "version": 1},
        "default_llm_profile": "def",
        "llm_profiles": {
            "def": {"provider": "mock", "model": "m1", "credentials_ref": "c1"}
        },
        "agents": [
            {"id": "dev_ag", "profile": "developer"},
            {"id": "rev_ag", "profile": "reviewer"},
        ],
        "nodes": nodes_list,
        "edges": edges_list,
    })


class CyclicDevReviewerLLM:
    def __init__(self, pass_on_iteration: int = 2) -> None:
        self.pass_on_iteration = pass_on_iteration
        self.dev_prompts: list[str] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        node_id = request.metadata.get("node_id")
        iteration = int(request.metadata.get("iteration", 1))

        if node_id == "developer":
            self.dev_prompts.append(request.prompt)
            return LLMResponse(
                model=request.model,
                content=f'{{"code": "v{iteration}_landing_html", "iter": {iteration}}}',
            )
        if node_id == "fallback_handler":
            return LLMResponse(
                model=request.model,
                content='{"code": "fallback_safe_html", "iter": 99}',
            )
        # reviewer
        if iteration < self.pass_on_iteration:
            return LLMResponse(
                model=request.model,
                content='{"verdict": "fail", "score": 40, "feedback": "Add missing Contact section"}',
            )
        return LLMResponse(
            model=request.model,
            content='{"verdict": "pass", "score": 95, "feedback": "LGTM"}',
        )


@pytest.mark.asyncio
async def test_developer_validator_reviewer_back_edge_loop_succeeds_on_iteration_2(tmp_path: Path):
    spec = _build_review_loop_spec(max_traversals=2)
    llm = CyclicDevReviewerLLM(pass_on_iteration=2)
    resolver = SnapshotSchemaResolver(SCHEMAS)

    async with open_storage(tmp_path, SystemClock()) as storage:
        engine = Engine(storage, llm_adapter=llm, schema_resolver=resolver)
        run = await engine.start_run(spec, {"task": "build landing"})

        assert run.status == RunStatus.succeeded
        out = await engine.get_run_output(run.run_id)
        assert out == {"final_code": "v2_landing_html"}

        # Verify Developer received Reviewer feedback on iteration 2
        assert len(llm.dev_prompts) == 2
        assert "Add missing Contact section" in llm.dev_prompts[1]

        # Verify back-edge traversal counter in DB
        traversals = await storage.read(lambda conn: edges_repo.list_edge_traversals(conn, run.run_id))
        assert list(traversals.values()) == [1]

        # Verify both iterations exist in node_executions
        all_nodes = await storage.read(lambda conn: nodes_repo.list_nodes(conn, run.run_id))
        dev_iters = [n.key.iteration for n in all_nodes if n.key.node_id == "developer"]
        assert dev_iters == [1, 2]


@pytest.mark.asyncio
async def test_back_edge_exhaustion_policies_fail_fallback_and_escalate(tmp_path: Path):
    resolver = SnapshotSchemaResolver(SCHEMAS)
    # LLM never returns 'pass' (pass_on_iteration=99)
    always_fail_llm = CyclicDevReviewerLLM(pass_on_iteration=99)

    # 1. FAIL policy
    async with open_storage(tmp_path / "db_fail", SystemClock()) as storage:
        spec_fail = _build_review_loop_spec(max_traversals=2, on_exhausted="fail")
        engine = Engine(storage, llm_adapter=always_fail_llm, schema_resolver=resolver)
        r_fail = await engine.start_run(spec_fail, {"task": "t"})
        assert r_fail.status == RunStatus.failed
        assert r_fail.error is not None
        assert r_fail.error.code == ErrorCode.back_edge_exhausted

    # 2. FALLBACK policy
    async with open_storage(tmp_path / "db_fb", SystemClock()) as storage:
        spec_fb = _build_review_loop_spec(
            max_traversals=1,
            on_exhausted="fallback",
            with_fallback=True,
        )
        engine = Engine(storage, llm_adapter=always_fail_llm, schema_resolver=resolver)
        r_fb = await engine.start_run(spec_fb, {"task": "t"})
        assert r_fb.status == RunStatus.succeeded
        out_fb = await engine.get_run_output(r_fb.run_id)
        assert out_fb == {"code": "fallback_safe_html", "iter": 99}

    # 3. ESCALATE policy
    async with open_storage(tmp_path / "db_esc", SystemClock()) as storage:
        spec_esc = _build_review_loop_spec(max_traversals=1, on_exhausted="escalate")
        engine = Engine(storage, llm_adapter=always_fail_llm, schema_resolver=resolver)
        r_esc = await engine.start_run(spec_esc, {"task": "t"})
        assert r_esc.status == RunStatus.waiting_for_approval