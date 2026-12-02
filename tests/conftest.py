import json
from pathlib import Path
from typing import Any

import socket
import pytest

from agent_runtime.contracts.pipeline import PipelineSpec
from tests.support import (
    FakeClock,
    SequentialIdGenerator,
    build_minimal_pipeline,
)
from tests.support.memory_resolver import InMemorySchemaResolver
from tests.support.validation_builder import OPEN_SCHEMA, WORK_SCHEMA_REF, valid_pipeline_dict

_ORIGINAL_CONNECT = socket.socket.connect

def _guarded_connect(self: socket.socket, address: Any) -> Any:
    host = address[0] if isinstance(address, tuple) else address
    host_str = str(host).lower()
    allowed_local = ("localhost", "127.0.0.1", "::1", "0.0.0.0")
    if not any(host_str == local or host_str.startswith("127.") for local in allowed_local):
        raise RuntimeError(
            f"Network socket access to non-localhost address '{address}' is strictly forbidden in test suite! "
            "Use respx or recorded cassettes for external LLM endpoints."
        )
    return _ORIGINAL_CONNECT(self, address)


@pytest.fixture(autouse=True, scope="session")
def enforce_no_external_network():
    """Session-wide guard strictly preventing unmocked outgoing internet traffic."""
    socket.socket.connect = _guarded_connect
    yield
    socket.socket.connect = _ORIGINAL_CONNECT


@pytest.fixture(autouse=True)
def isolate_runtime_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    runtime_home = tmp_path / "runtime_home"
    runtime_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AGENT_RUNTIME_HOME", str(runtime_home))
    return runtime_home


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    tests_dir = Path(__file__).resolve().parent
    for candidate in ("fixtures", "fixture"):
        path = tests_dir / candidate
        if path.is_dir():
            return path
    raise FileNotFoundError(f"Fixtures directory not found in {tests_dir}")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def ids() -> SequentialIdGenerator:
    return SequentialIdGenerator()


@pytest.fixture
def example_pipeline_data(fixtures_dir: Path) -> dict[str, Any]:
    example_path = fixtures_dir / "pipeline_example.json"
    with example_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def minimal_pipeline() -> PipelineSpec:
    return build_minimal_pipeline()


@pytest.fixture
def data() -> dict[str, Any]:
    return valid_pipeline_dict()


@pytest.fixture
def resolver() -> InMemorySchemaResolver:
    return InMemorySchemaResolver({WORK_SCHEMA_REF: OPEN_SCHEMA})