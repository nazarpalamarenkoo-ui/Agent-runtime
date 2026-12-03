from __future__ import annotations

from pathlib import Path
import sys
import pytest

from agent_runtime.context.contracts import (
    ContextBudgetConfig,
    ReactionKind,
    Turn,
    TurnReaction,
)
from agent_runtime.context.estimator import HeuristicTokenEstimator
from agent_runtime.context.manager import compile_context
from agent_runtime.engine.executors.verify_registry import (
    load_project_verify_steps,
    run_universal_verification,
)
from agent_runtime.llm.contracts import (
    ChatMessage,
    ToolCallFunction,
    ToolCallMessage,
)


def test_agent_runtime_yml_verify_expect_and_forbid_stdout(tmp_path: Path) -> None:
    py = sys.executable.replace("\\", "/")
    yml = tmp_path / ".agent-runtime.yml"
    yml.write_text(
        f"""
        verify:
        - name: qemu_boot_sim
            cmd: '"{py}" -c "print(123, ''BOOT_OK KERNEL_INIT_OK'')"'
            timeout: 20
            expect_stdout: "KERNEL_INIT_OK"
            forbid_stdout: "PANIC|Triple fault"
        """,
        encoding="utf-8",
    )

    steps = load_project_verify_steps(tmp_path)
    assert steps is not None and len(steps) == 1
    assert steps[0].name == "qemu_boot_sim"

    errors = run_universal_verification(tmp_path)
    assert errors == []

    # Now simulate a kernel panic matching forbid_stdout
    yml.write_text(
        f"""
        verify:
        - name: qemu_boot_sim
            cmd: '"{py}" -c "print(123, ''BOOT_OK Triple fault'')"'
            timeout: 20
            expect_stdout: "BOOT_OK"
            forbid_stdout: "PANIC|Triple fault"
        """,
        encoding="utf-8",
    )
    errors_panic = run_universal_verification(tmp_path)
    assert len(errors_panic) == 1
    assert "forbidden pattern" in errors_panic[0]


def test_agent_runtime_yml_blocks_cwd_escape(tmp_path: Path) -> None:
    (tmp_path / ".agent-runtime.yml").write_text(
        """
        verify:
        - name: escape_attempt
            cmd: "echo hi"
            cwd: "../../"
        """,
        encoding="utf-8",
    )
    errors = run_universal_verification(tmp_path)
    assert len(errors) == 1
    assert "SECURITY_DENIED" in errors[0]


def test_context_compaction_preserves_modified_files_and_cache_prefix() -> None:
    estimator = HeuristicTokenEstimator(bytes_per_token=2.5)
    budget = ContextBudgetConfig(
        context_window=2200,
        reserved_response_tokens=300,
        safety_margin_ratio=0.1,
    )

    turns: list[Turn] = []
    for i in range(1, 13):
        tc_id = f"tc_{i}"
        tc = ToolCallMessage(
            id=tc_id,
            function=ToolCallFunction(
                name="fs__write_file",
                arguments={"path": f"kernel/mod_{i}.c", "content": f"int fn_{i}() {{ return {i}; }}\n" * 8},
            ),
        )
        rx = TurnReaction(
            call_id=tc_id,
            kind=ReactionKind.tool_result,
            tool_name="fs",
            content=f"Wrote kernel/mod_{i}.c successfully. " + ("x" * 240),
            is_error=(i == 2),
        )
        turns.append(
            Turn(
                step=i,
                assistant_message=ChatMessage(
                    role="assistant",
                    content=f"Implementing module {i}",
                    tool_calls=(tc,),
                ),
                reactions=(rx,),
            )
        )

    compiled = compile_context(
        budget_config=budget,
        estimator=estimator,
        system_prompt="You are a kernel engineer.",
        task_prompt="Build the OS kernel.",
        turns=tuple(turns),
        append_state_as_trailing_message=True,
    )

    assert compiled.report.turns_dropped_count > 0
    # Prefix caching preserved: message[0] is system, message[1] is unchanged base task prompt
    assert compiled.messages[0].role == "system"
    assert compiled.messages[1].role == "user"
    assert compiled.messages[1].content == "Build the OS kernel."

    # Compacted history message preserves earlier modified files
    all_text = "\n".join(m.content or "" for m in compiled.messages)
    assert "<compacted_history" in all_text
    assert "kernel/mod_1.c" in all_text
