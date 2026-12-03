from enum import StrEnum

import pytest

from agent_runtime.state_machine.errors import InvalidTransition, TableDefinitionError
from agent_runtime.state_machine.table import Rule, TransitionTable, rule


class S(StrEnum):
    INIT = "init"
    ACTIVE = "active"
    BLOCKED = "blocked"
    SUCCESS = "success"
    FAILURE = "failure"


class T(StrEnum):
    START = "start"
    BLOCK = "block"
    RESOLVE = "resolve"
    CANCEL = "cancel"


def test_rule_helper_construction() -> None:
    r1 = rule(S.INIT, T.START, S.ACTIVE)
    assert r1.sources == frozenset({S.INIT})
    assert r1.trigger == T.START
    assert r1.target == S.ACTIVE

    r2 = rule([S.INIT, S.BLOCKED], T.CANCEL, S.FAILURE)
    assert r2.sources == frozenset({S.INIT, S.BLOCKED})
    assert r2.trigger == T.CANCEL
    assert r2.target == S.FAILURE


def test_table_definition_duplicate_pairs() -> None:
    with pytest.raises(TableDefinitionError, match=r"dummy: duplicate transition \(init, start\)"):
        TransitionTable(
            name="dummy",
            states=S,
            triggers=T,
            initial=S.INIT,
            terminal=frozenset({S.SUCCESS, S.FAILURE}),
            rules=[
                rule(S.INIT, T.START, S.ACTIVE),
                rule(S.INIT, T.START, S.ACTIVE),
            ],
        )

    with pytest.raises(TableDefinitionError, match=r"dummy: duplicate transition \(init, start\)"):
        TransitionTable(
            name="dummy",
            states=S,
            triggers=T,
            initial=S.INIT,
            terminal=frozenset({S.SUCCESS, S.FAILURE}),
            rules=[
                rule(S.INIT, T.START, S.ACTIVE),
                rule(S.INIT, T.START, S.BLOCKED),
            ],
        )


def test_table_definition_terminal_outgoing() -> None:
    with pytest.raises(TableDefinitionError, match="dummy: terminal state 'success' cannot have outgoing transitions"):
        TransitionTable(
            name="dummy",
            states=S,
            triggers=T,
            initial=S.INIT,
            terminal=frozenset({S.SUCCESS, S.FAILURE}),
            rules=[rule(S.SUCCESS, T.START, S.ACTIVE)],
        )


def test_table_definition_self_loop() -> None:
    with pytest.raises(TableDefinitionError, match=r"dummy: self-loop transition \(active, block\)"):
        TransitionTable(
            name="dummy",
            states=S,
            triggers=T,
            initial=S.INIT,
            terminal=frozenset({S.SUCCESS, S.FAILURE}),
            rules=[rule(S.ACTIVE, T.BLOCK, S.ACTIVE)],
        )


def test_table_definition_empty_sources() -> None:
    with pytest.raises(TableDefinitionError, match="dummy: rule for trigger 'start' has empty sources"):
        TransitionTable(
            name="dummy",
            states=S,
            triggers=T,
            initial=S.INIT,
            terminal=frozenset({S.SUCCESS, S.FAILURE}),
            rules=[Rule(sources=frozenset(), trigger=T.START, target=S.ACTIVE)],
        )


def test_table_definition_initial_in_terminal() -> None:
    with pytest.raises(TableDefinitionError, match="dummy: initial state 'success' cannot be terminal"):
        TransitionTable(
            name="dummy",
            states=S,
            triggers=T,
            initial=S.SUCCESS,
            terminal=frozenset({S.SUCCESS, S.FAILURE}),
            rules=[],
        )


def test_raw_strings_rejected_with_type_error() -> None:
    table = TransitionTable(
        name="dummy",
        states=S,
        triggers=T,
        initial=S.INIT,
        terminal=frozenset({S.SUCCESS}),
        rules=[rule(S.INIT, T.START, S.ACTIVE)],
    )

    with pytest.raises(TypeError, match="dummy: state must be an instance of S"):
        table.apply("init", T.START)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="dummy: trigger must be an instance of T"):
        table.apply(S.INIT, "start")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="dummy: state must be an instance of S"):
        table.can("init", T.START)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="dummy: state must be an instance of S"):
        table.allowed("init")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="dummy: state must be an instance of S"):
        table.is_terminal("init")  # type: ignore[arg-type]


def test_table_runtime_properties_and_methods() -> None:
    table = TransitionTable(
        name="dummy",
        states=S,
        triggers=T,
        initial=S.INIT,
        terminal=frozenset({S.SUCCESS, S.FAILURE}),
        rules=[
            rule(S.INIT, T.START, S.ACTIVE),
            rule(S.ACTIVE, T.CANCEL, S.FAILURE),
        ],
    )

    assert table.name == "dummy"
    assert table.initial == S.INIT
    assert table.terminal == frozenset({S.SUCCESS, S.FAILURE})
    assert len(table.transitions) == 2

    assert table.can(S.INIT, T.START) is True
    assert table.apply(S.INIT, T.START) == S.ACTIVE

    assert table.can(S.INIT, T.CANCEL) is False
    with pytest.raises(InvalidTransition) as exc_info:
        table.apply(S.INIT, T.CANCEL)
    assert exc_info.value.allowed == frozenset({T.START})

    assert table.allowed(S.INIT) == frozenset({T.START})
    assert table.allowed(S.SUCCESS) == frozenset()