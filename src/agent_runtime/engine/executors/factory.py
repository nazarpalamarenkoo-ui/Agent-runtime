import asyncio
from collections.abc import Callable, Mapping
import inspect
from pathlib import Path
from typing import Any, Final

from agent_runtime.common.clock import Clock
from agent_runtime.common.ids import IdGenerator, RunId
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.agent import LLMProfile
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.engine.executors.agent import AgentExecutor
from agent_runtime.engine.executors.base import NodeExecutionError, NodeExecutor
from agent_runtime.engine.executors.passthrough import (
    PassthroughInputExecutor,
    PassthroughOutputExecutor,
)
from agent_runtime.contracts.nodes import (
    AgentNode,
    BaseNode,
    CodeNode,
    ConditionNode,
    ForEachNode,
    HttpNode,
    HumanGateNode,
    InputNode,
    KnowledgeSearchNode,
    McpCallNode,
    MergeNode,
    ModelInferNode,
    OutputNode,
    ParallelNode,
    ValidatorNode,
)
from agent_runtime.engine.executors.knowledge import KnowledgeSearchExecutor
from agent_runtime.engine.executors.merge import MergeNodeExecutor, ParallelNodeExecutor
from agent_runtime.engine.executors.model_infer import ModelInferNodeExecutor
from agent_runtime.engine.executors.n8n_nodes import (
    CodeNodeExecutor,
    ForEachNodeExecutor,
    HttpNodeExecutor,
    HumanGateNodeExecutor,
    McpCallNodeExecutor,
)
from agent_runtime.engine.executors.validator import DeterministicValidatorExecutor
from agent_runtime.llm.adapter import LLMAdapter
from agent_runtime.llm.contracts import LLMRequest, LLMResponse
from agent_runtime.llm.openai_compat import OpenAICompatAdapter
from agent_runtime.mcp.manager import McpSessionManager
from agent_runtime.storage.database import Storage
from agent_runtime.validation.schema_resolver import SchemaResolver

AdapterFactory = Callable[[LLMProfile], LLMAdapter]

DEFAULT_PROVIDER_BASE_URLS: Final[dict[str, str]] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "grok": "https://api.x.ai/v1",
    "xai": "https://api.x.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "mistral": "https://api.mistral.ai/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "github": "https://models.inference.ai.azure.com",
    "ollama": "http://127.0.0.1:11434/v1",
}


class SemaphoreLLMAdapter:
    """Per-credentials_ref semaphore wrapper for custom or test LLM adapters."""

    def __init__(
        self,
        inner: LLMAdapter,
        get_semaphore: Callable[[], asyncio.Semaphore],
    ) -> None:
        self.inner = inner
        self._get_semaphore = get_semaphore

    async def generate(self, request: LLMRequest) -> LLMResponse:
        sem = self._get_semaphore()
        async with sem:
            return await self.inner.generate(request)

    async def aclose(self) -> None:
        aclose_fn = getattr(self.inner, "aclose", None)
        if callable(aclose_fn):
            res = aclose_fn()
            if inspect.isawaitable(res):
                await res

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class CachingAdapterFactory:

    def __init__(
        self,
        source: LLMAdapter | Mapping[str, LLMAdapter] | AdapterFactory | None,
        secret_store: SecretStore | None = None,
        max_concurrent_per_credential: int = 4,
    ) -> None:
        self.source = source
        self.secret_store = secret_store
        self.max_concurrent_per_credential = max(1, int(max_concurrent_per_credential))
        self.cache: dict[tuple[str, str | None, str], LLMAdapter] = {}
        self._semaphores: dict[tuple[int, str], asyncio.Semaphore] = {}

    async def invalidate_cache(self, credentials_ref: str | None = None) -> int:
        """Invalidates and closes cached LLM adapters (all or for a specific credentials_ref)."""
        to_remove = [
            k for k in self.cache
            if credentials_ref is None or k[2] == credentials_ref
        ]
        removed_adapters = [self.cache.pop(k) for k in to_remove]
        for adapter in removed_adapters:
            aclose_fn = getattr(adapter, "aclose", None)
            if callable(aclose_fn):
                try:
                    res = aclose_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
        return len(removed_adapters)

    def get_credential_semaphore(self, credentials_ref: str) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        key = (id(loop), credentials_ref)
        sem = self._semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(self.max_concurrent_per_credential)
            self._semaphores[key] = sem
        return sem

    def __call__(self, profile: LLMProfile) -> LLMAdapter:
        cache_key = (profile.provider, profile.base_url, profile.credentials_ref)
        if cache_key in self.cache:
            return self.cache[cache_key]

        source = self.source
        cred_ref = profile.credentials_ref

        if callable(source) and not isinstance(source, Mapping):
            adapter = source(profile)
        elif isinstance(source, Mapping):
            matched = source.get(profile.provider) or source.get(profile.credentials_ref)
            if matched is None:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"No adapter found in mapping for provider '{profile.provider}'",
                    )
                )
            adapter = matched
        elif source is not None:
            adapter = source
        elif self.secret_store is not None or profile.provider.lower() == "ollama":
            entry = self.secret_store.get_secret(profile.credentials_ref) if self.secret_store is not None else None
            if entry is None:
                if profile.provider.lower() == "ollama":
                    from pydantic import SecretStr
                    secret_val = SecretStr("ollama")
                    allowed_hosts_val = frozenset({"127.0.0.1", "localhost"})
                else:
                    raise NodeExecutionError(
                        StructuredError.create(
                            code=ErrorCode.internal_error,
                            message=f"Credentials reference '{profile.credentials_ref}' not found in SecretStore",
                        )
                    )
            else:
                secret_val = entry.secret
                allowed_hosts_val = entry.allowed_hosts
            base_url = profile.base_url or DEFAULT_PROVIDER_BASE_URLS.get(profile.provider.lower())
            if not base_url:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"No base_url configured for provider '{profile.provider}'. Specify base_url in LLMProfile.",
                    )
                )
            adapter = OpenAICompatAdapter(
                base_url=base_url,
                secret=secret_val,
                allowed_hosts=allowed_hosts_val,
                get_semaphore=lambda: self.get_credential_semaphore(cred_ref),
            )
        else:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message="No LLMAdapter, Mapping, AdapterFactory, or SecretStore provided",
                )
            )

        self.cache[cache_key] = adapter
        return adapter


def build_caching_adapter_factory(
    source: LLMAdapter | Mapping[str, LLMAdapter] | AdapterFactory | None,
    secret_store: SecretStore | None = None,
    max_concurrent_per_credential: int = 4,
) -> CachingAdapterFactory:
    return CachingAdapterFactory(
        source,
        secret_store,
        max_concurrent_per_credential=max_concurrent_per_credential,
    )


def create_node_executor(
    spec: PipelineSpec,
    node_spec: BaseNode,
    adapter_factory: AdapterFactory,
    storage: Storage,
    id_generator: IdGenerator,
    clock: Clock,
    schema_resolver: SchemaResolver | None,
    mcp_manager: McpSessionManager | None = None,
    run_id: RunId | None = None,
    workspace_dir: Path | None = None,
) -> NodeExecutor:
    if isinstance(node_spec, InputNode):
        return PassthroughInputExecutor(node_spec, schema_resolver)

    if isinstance(node_spec, OutputNode):
        return PassthroughOutputExecutor(node_spec, schema_resolver)

    if isinstance(node_spec, ValidatorNode):
        return DeterministicValidatorExecutor(
            node_spec,
            schema_resolver=schema_resolver,
            workspace_dir=workspace_dir,
        )

    if isinstance(node_spec, KnowledgeSearchNode):
        return KnowledgeSearchExecutor(
            node_spec=node_spec,
            storage=storage,
            clock=clock,
            schema_resolver=schema_resolver,
            workspace_dir=workspace_dir,
        )
    
    if isinstance(node_spec, ParallelNode):
        return ParallelNodeExecutor(node_spec)

    if isinstance(node_spec, MergeNode):
        return MergeNodeExecutor(node_spec, schema_resolver=schema_resolver)

    secret_store = getattr(adapter_factory, "secret_store", None)

    if isinstance(node_spec, HttpNode):
        return HttpNodeExecutor(
            node_spec,
            secret_store=secret_store,
            schema_resolver=schema_resolver,
        )

    if isinstance(node_spec, McpCallNode):
        return McpCallNodeExecutor(
            node_spec,
            mcp_manager=mcp_manager,
            workspace_dir=workspace_dir,
            schema_resolver=schema_resolver,
        )

    if isinstance(node_spec, CodeNode):
        return CodeNodeExecutor(
            node_spec,
            workspace_dir=workspace_dir,
            schema_resolver=schema_resolver,
        )

    if isinstance(node_spec, HumanGateNode):
        return HumanGateNodeExecutor(
            node_spec,
            storage=storage,
            id_generator=id_generator,
            schema_resolver=schema_resolver,
        )

    if isinstance(node_spec, ForEachNode):
        return ForEachNodeExecutor(
            node_spec,
            secret_store=secret_store,
            mcp_manager=mcp_manager,
            workspace_dir=workspace_dir,
            schema_resolver=schema_resolver,
        )

    if isinstance(node_spec, ModelInferNode):
        return ModelInferNodeExecutor(
            node_spec,
            storage=storage,
            id_generator=id_generator,
            clock=clock,
            secret_store=secret_store,
            workspace_dir=workspace_dir,
            schema_resolver=schema_resolver,
        )

    if isinstance(node_spec, AgentNode):
        agent = next((a for a in spec.agents if a.id == node_spec.agent_id), None)
        if agent is None:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"Agent '{node_spec.agent_id}' not found in spec",
                )
            )

        profile_id = spec.effective_llm_profile_id(agent)
        llm_profile = spec.llm_profiles.get(profile_id) if profile_id else None
        if llm_profile is None:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.internal_error,
                    message=f"LLM profile '{profile_id}' not found for agent '{agent.id}'",
                )
            )

        adapter = adapter_factory(llm_profile)
        if isinstance(adapter_factory, CachingAdapterFactory) and not isinstance(
            adapter, OpenAICompatAdapter | SemaphoreLLMAdapter
        ):
            cred_ref = llm_profile.credentials_ref
            adapter = SemaphoreLLMAdapter(
                adapter,
                lambda: adapter_factory.get_credential_semaphore(cred_ref),
            )

        return AgentExecutor(
            spec=spec,
            node_spec=node_spec,
            llm_adapter=adapter,
            storage=storage,
            id_generator=id_generator,
            clock=clock,
            schema_resolver=schema_resolver,
            mcp_manager=mcp_manager,
            workspace_dir=workspace_dir,
            adapter_factory=adapter_factory,
        )

    raise NodeExecutionError(
        StructuredError.create(
            code=ErrorCode.unsupported_feature,
            message=f"Unsupported node type: '{getattr(node_spec, 'type', type(node_spec))}'",
        )
    )