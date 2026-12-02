from agent_runtime.common.ids import (
    CallId,
    DeterministicIdGenerator,
    IdGenerator,
    UuidIdGenerator,
)


def test_uuid_id_generator_contract() -> None:
    """Verify UuidIdGenerator implements IdGenerator and creates CallId with correct prefix."""
    generator: IdGenerator = UuidIdGenerator()

    call_id = generator.call_id()
    run_id = generator.run_id()
    artifact_id = generator.artifact_id()
    payload_id = generator.payload_id()

    assert isinstance(call_id, str)
    assert call_id.startswith("call_")
    # Prefix "call_" (5) + 32 hex chars = 37 characters
    assert len(call_id) == 37

    assert isinstance(run_id, str) and run_id.startswith("run_")
    assert isinstance(artifact_id, str) and artifact_id.startswith("artifact_")
    assert isinstance(payload_id, str) and payload_id.startswith("payload_")

    # Ensure consecutive calls generate unique IDs
    assert generator.call_id() != generator.call_id()


def test_deterministic_id_generator() -> None:
    """Verify DeterministicIdGenerator generates reproducible sequential IDs."""
    gen = DeterministicIdGenerator(prefix="mock")

    assert gen.call_id() == "call_mock_1"
    assert gen.call_id() == "call_mock_2"
    assert gen.run_id() == "run_mock_1"
    assert gen.artifact_id() == "artifact_mock_1"
    assert gen.payload_id() == "payload_mock_1"