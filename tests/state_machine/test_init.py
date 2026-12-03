import agent_runtime.state_machine as sm


def test_public_api_exports() -> None:
    expected_exports = {
        "InvalidTransition",
        "NODE_INITIAL",
        "NODE_TRANSITIONS",
        "RUN_INITIAL",
        "RUN_TRANSITIONS",
        "StateMachineError",
        "TableDefinitionError",
        "TransitionTable",
        "next_node_status",
        "next_run_status",
    }

    assert set(sm.__all__) == expected_exports
    assert len(sm.__all__) == 10

    for symbol in sm.__all__:
        assert hasattr(sm, symbol), f"The symbol {symbol} is missing from the package"