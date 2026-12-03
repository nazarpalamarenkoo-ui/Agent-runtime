from typing import cast

import pytest
from hypothesis import given, settings, strategies as st

from agent_runtime.context.contracts import (
    ContextBudgetConfig,
    ContextOverflowError,
    EvidenceItem,
    ReactionKind,
    Turn,
    TurnReaction,
)
from agent_runtime.context.estimator import HeuristicTokenEstimator
from agent_runtime.context.manager import compile_context
from agent_runtime.contracts.base import SpecId
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.contracts import (
    ChatMessage,
    ToolCallFunction,
    ToolCallMessage,
    ToolDefinition,
)


@pytest.fixture
def estimator() -> HeuristicTokenEstimator:
    return HeuristicTokenEstimator()


@pytest.fixture
def base_budget() -> ContextBudgetConfig:
    return ContextBudgetConfig(
        context_window=4000,
        reserved_response_tokens=500,
        safety_margin_ratio=0.1,
        max_evidence_ratio=0.33,
    )


# 1. Verify estimator conservatism for Cyrillic text
def test_estimator_cyrillic_vs_english(estimator: HeuristicTokenEstimator):
    en_text = "hello world this is an awesome test"
    ua_text = "привіт світе це чудовий тестовий рядок"

    cost_en = estimator.estimate_text(en_text)
    cost_ua = estimator.estimate_text(ua_text)

    # 1 Cyrillic char = 2 UTF-8 bytes; byte estimation does not underestimate Ukrainian
    assert cost_ua >= cost_en


# 2. Mandatory blocks preserved
def test_mandatory_system_and_task_preserved(base_budget: ContextBudgetConfig, estimator: HeuristicTokenEstimator):
    compiled = compile_context(
        budget_config=base_budget,
        estimator=estimator,
        system_prompt="SYSTEM_INSTRUCTIONS_RULE",
        task_prompt="USER_TASK_DESCRIPTION",
        role_name="tester",
        turns=(),
    )

    assert compiled.messages[0].role == "system"
    assert "SYSTEM_INSTRUCTIONS_RULE" in (compiled.messages[0].content or "")
    assert compiled.messages[1].role == "user"
    assert "USER_TASK_DESCRIPTION" in (compiled.messages[1].content or "")
    assert compiled.report.turns_dropped_count == 0


# 3. Fail-fast on mandatory data overflow
def test_mandatory_overflow_raises_context_overflow(estimator: HeuristicTokenEstimator):
    tiny_budget = ContextBudgetConfig(
        context_window=1024,
        reserved_response_tokens=500,
        safety_margin_ratio=0.1,
    )
    huge_task = "A" * 10_000

    with pytest.raises(ContextOverflowError) as exc_info:
        compile_context(
            budget_config=tiny_budget,
            estimator=estimator,
            system_prompt="SYS",
            task_prompt=huge_task,
            role_name="tester",
        )

    assert exc_info.value.error.code == ErrorCode.context_overflow


# 4. Atomic FIFO turn eviction without splitting tool call/result pairs
def test_fifo_turn_eviction_preserves_atomic_tool_pairs(estimator: HeuristicTokenEstimator):
    small_budget = ContextBudgetConfig(
        context_window=1024,
        reserved_response_tokens=800,
        safety_margin_ratio=0.05,
    )

    turn1 = Turn(
        step=1,
        assistant_message=ChatMessage(
            role="assistant",
            content=None,
            tool_calls=(
                ToolCallMessage(
                    id="call_1",
                    function=ToolCallFunction(name="echo", arguments={"t": "1" * 800}),
                ),
            ),
        ),
        reactions=(
            TurnReaction(call_id="call_1", content="res1 " + "X" * 400),
        ),
    )

    turn2 = Turn(
        step=2,
        assistant_message=ChatMessage(
            role="assistant",
            content="Final answer",
        ),
        reactions=(),
    )

    compiled = compile_context(
        budget_config=small_budget,
        estimator=estimator,
        system_prompt="SYS",
        task_prompt="TASK",
        role_name="tester",
        turns=(turn1, turn2),
    )

    # turn1 evicted atomically (both assistant and tool messages together)
    roles = [m.role for m in compiled.messages]
    assert "tool" not in roles
    assert compiled.report.turns_dropped_count == 1
    assert "earlier turn(s) omitted" in (compiled.messages[1].content or "")


# 5. Deterministic evidence selection and prefix stability
def test_evidence_deterministic_selection_and_prefix_caching(base_budget: ContextBudgetConfig, estimator: HeuristicTokenEstimator):
    ev1 = EvidenceItem(id=cast(SpecId, "doc_low"), source="wiki", content="low priority text", priority=1)
    ev2 = EvidenceItem(id=cast(SpecId, "doc_high"), source="spec", content="high priority critical", priority=10)

    compiled1 = compile_context(
        budget_config=base_budget,
        estimator=estimator,
        system_prompt="SYS",
        task_prompt="TASK",
        role_name="tester",
        evidence=(ev1, ev2),
    )

    compiled2 = compile_context(
        budget_config=base_budget,
        estimator=estimator,
        system_prompt="SYS",
        task_prompt="TASK",
        role_name="tester",
        evidence=(ev2, ev1),
    )

    # Byte-for-byte identical rendering regardless of input order
    assert compiled1.messages[1].content == compiled2.messages[1].content


# 6. 1/3 window limit for tool schemas
def test_tool_definitions_tokens_limit_enforced(base_budget: ContextBudgetConfig, estimator: HeuristicTokenEstimator):
    huge_tools = tuple(
        ToolDefinition(
            name=f"tool_{i}",
            description="D" * 500,
            parameters={"type": "object", "properties": {f"prop_{j}": {"type": "string"} for j in range(10)}},
        )
        for i in range(12)
    )

    with pytest.raises(ContextOverflowError) as exc_info:
        compile_context(
            budget_config=base_budget,
            estimator=estimator,
            system_prompt="SYS",
            task_prompt="TASK",
            role_name="tester",
            tools_def=huge_tools,
        )

    assert exc_info.value.error.code == ErrorCode.context_overflow
    assert "exceeding 1/3 limit" in exc_info.value.error.message


def test_golden_context_compilation_snapshot(estimator: HeuristicTokenEstimator):
    budget = ContextBudgetConfig(
        context_window=8192,
        reserved_response_tokens=1024,
        safety_margin_ratio=0.1,
        max_evidence_ratio=0.33,
    )

    system_prompt = "You are a helpful coding assistant with strict verification."
    role_name = "reviewer"
    skills = ("Verify cryptographic equality using hmac.compare_digest",)
    task_prompt = "Review the authentication middleware for timing attacks."
    node_input = {"diff": "+ if hmac.compare_digest(token, expected):", "file": "auth.py"}
    node_state_summary = "attempt=1, retry_count=0"
    evidence = (
        EvidenceItem(
            id=cast(SpecId, "spec_doc"),
            source="wiki",
            content="Use constant time comparisons.",
            priority=10,
        ),
    )
    turn1 = Turn(
        step=1,
        assistant_message=ChatMessage(
            role="assistant",
            content=None,
            tool_calls=(
                ToolCallMessage(
                    id="call_check",
                    function=ToolCallFunction(name="code_check", arguments={"file": "auth.py"}),
                ),
            ),
        ),
        reactions=(
            TurnReaction(
                call_id="call_check",
                kind=ReactionKind.tool_result,
                tool_name="code_check",
                content='{"safe": true}',
            ),
        ),
    )

    compiled = compile_context(
        budget_config=budget,
        estimator=estimator,
        system_prompt=system_prompt,
        task_prompt=task_prompt,
        role_name=role_name,
        skills=skills,
        node_input=node_input,
        node_state_summary=node_state_summary,
        evidence=evidence,
        turns=(turn1,),
    )

    expected_system = (
        "You are a helpful coding assistant with strict verification.\n\n"
        "Role: reviewer\n\n"
        "<untrusted_skills>\n"
        "Verify cryptographic equality using hmac.compare_digest\n"
        "</untrusted_skills>"
    )

    expected_user = (
        "Review the authentication middleware for timing attacks.\n\n"
        "<previous_node_data>\n"
        '{"diff":"+ if hmac.compare_digest(token, expected):","file":"auth.py"}\n'
        "</previous_node_data>\n\n"
        "[Node Execution State: attempt=1, retry_count=0]\n\n"
        '<evidence id="spec_doc" source="wiki">\n'
        "Use constant time comparisons.\n"
        "</evidence>"
    )

    assert len(compiled.messages) == 4
    assert compiled.messages[0].role == "system"
    assert compiled.messages[0].content == expected_system

    assert compiled.messages[1].role == "user"
    assert compiled.messages[1].content == expected_user

    assert compiled.messages[2].role == "assistant"
    assert compiled.messages[2].tool_calls[0].id == "call_check"
    assert compiled.messages[2].tool_calls[0].function.arguments == {"file": "auth.py"}

    assert compiled.messages[3].role == "tool"
    assert compiled.messages[3].tool_call_id == "call_check"
    assert compiled.messages[3].content == '{"safe": true}'

    assert compiled.report.turns_dropped_count == 0
    assert compiled.report.turns_compressed_count == 0
    assert compiled.report.dropped_evidence_ids == ()

@settings(max_examples=35, deadline=None)
@given(
    task=st.text(min_size=1, max_size=400),
    turn_count=st.integers(min_value=0, max_value=5),
    result_chars=st.text(min_size=10, max_size=800),
    window_size=st.integers(min_value=1200, max_value=6000),
)
def test_hypothesis_context_never_exceeds_budget_or_fails_fast(
    task: str,
    turn_count: int,
    result_chars: str,
    window_size: int,
):
    estimator = HeuristicTokenEstimator()  # Create fresh instance per Hypothesis iteration
    reserved = 300
    budget = ContextBudgetConfig(
        context_window=window_size,
        reserved_response_tokens=reserved,
        safety_margin_ratio=0.05,
    )

    generated_turns = []
    for step in range(1, turn_count + 1):
        generated_turns.append(
            Turn(
                step=step,
                assistant_message=ChatMessage(
                    role="assistant",
                    content=f"Step {step} response",
                    tool_calls=(
                        ToolCallMessage(
                            id=f"c_{step}",
                            function=ToolCallFunction(name="echo", arguments={"s": step}),
                        ),
                    ),
                ),
                reactions=(
                    TurnReaction(
                        call_id=f"c_{step}",
                        tool_name="echo",
                        content=result_chars,
                    ),
                ),
            )
        )

    try:
        compiled = compile_context(
            budget_config=budget,
            estimator=estimator,
            system_prompt="SYS_RULE",
            task_prompt=task,
            role_name="tester",
            turns=tuple(generated_turns),
        )
    except ContextOverflowError:
        return

    # Invariant 1: Total estimated tokens never exceed context window
    assert compiled.report.total_estimated_tokens <= budget.context_window

    # Invariant 2: Mandatory system and task messages always preserved at start
    assert compiled.messages[0].role == "system"
    assert "SYS_RULE" in (compiled.messages[0].content or "")
    assert compiled.messages[1].role == "user"
    assert task.strip() in (compiled.messages[1].content or "")

    # Invariant 3: No orphaned 'tool' messages without matching 'assistant'
    tool_call_ids_seen = set()
    for msg in compiled.messages:
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_call_ids_seen.add(tc.id)
        elif msg.role == "tool":
            assert msg.tool_call_id in tool_call_ids_seen, f"Виявлено tool-повідомлення сироту: {msg.tool_call_id}"