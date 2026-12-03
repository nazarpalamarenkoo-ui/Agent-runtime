from agent_runtime.common.secrets import DictSecretStore
from agent_runtime.contracts.agent import LLMProfile
from agent_runtime.engine.executors.factory import build_caching_adapter_factory
from agent_runtime.llm.openai_compat import OpenAICompatAdapter
from tests.support.fake_llm import FakeLLMAdapter


def test_adapter_factory_caching() -> None:
    secret_store = DictSecretStore({
        "key1": ("sk-secret", ["api.openai.com"]),
    })
    factory = build_caching_adapter_factory(None, secret_store=secret_store)

    p1 = LLMProfile(provider="openai", model="gpt-4o", credentials_ref="key1")
    p2 = LLMProfile(provider="openai", model="gpt-4o", credentials_ref="key1")

    a1 = factory(p1)
    a2 = factory(p2)

    assert a1 is a2
    assert isinstance(a1, OpenAICompatAdapter)


def test_adapter_factory_dict_backward_compatibility() -> None:
    fake = FakeLLMAdapter()
    factory = build_caching_adapter_factory({"openai": fake})

    p = LLMProfile(provider="openai", model="gpt-4o", credentials_ref="any")
    assert factory(p) is fake