from typing import Final

from pydantic import Field

from agent_runtime.contracts.base import (
    StrictFiniteFloat,
    StrictInt,
    StrictModel,
)

DEFAULT_MAX_PARALLEL: Final[int] = 4
DEFAULT_MAX_ACTIVE_RUNS: Final[int] = 3
DEFAULT_MAX_CONCURRENT_LLM_CALLS: Final[int] = 4
DEFAULT_POLL_INTERVAL: Final[float] = 0.5
DEFAULT_NODE_TIMEOUT: Final[float] = 180.0


class EngineConfig(StrictModel):

    max_parallel_nodes: StrictInt = Field(
        default=DEFAULT_MAX_PARALLEL,
        ge=1,
        le=64,
        description="Maximum concurrent node executor tasks per run",
    )
    max_active_runs: StrictInt = Field(
        default=DEFAULT_MAX_ACTIVE_RUNS,
        ge=1,
        le=64,
        description="Maximum simultaneously executing runs in the engine",
    )
    max_concurrent_llm_calls_per_credential: StrictInt = Field(
        default=DEFAULT_MAX_CONCURRENT_LLM_CALLS,
        ge=1,
        le=64,
        description="Semaphore limit for concurrent LLM calls sharing a credentials_ref",
    )
    poll_interval_seconds: StrictFiniteFloat = Field(
        default=DEFAULT_POLL_INTERVAL,
        gt=0.0,
        le=10.0,
        description="Fallback sleep interval in the event loop",
    )
    default_timeout_seconds: StrictFiniteFloat = Field(
        default=DEFAULT_NODE_TIMEOUT,
        gt=0.0,
        le=3600.0,
        description="Fallback timeout for nodes without explicit configuration",
    )