from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    provider: str
    model: str
    effective_context_window: int
    effective_reserved_tokens: int
    use_sse_streaming: bool = False
    supports_json_object_mode: bool = True
    groq_tpm_ceiling: int | None = None
    groq_otpm_cap: int | None = None
    is_reasoning_model: bool = False


def resolve_model_capabilities(
    *,
    provider: str,
    model: str,
    base_url: str = "",
    context_window: int = 32_768,
    reserved_response_tokens: int = 2048,
    owns_client: bool = True,
) -> ModelCapabilities:
    prov = provider.strip().lower()
    mod = model.strip().lower()
    url = base_url.strip().lower()

    is_groq = prov == "groq" or "groq.com" in url
    is_local_ollama = owns_client and (
        prov == "ollama"
        or (":11434" in url and ("127.0.0.1" in url or "localhost" in url))
    )
    is_reasoning = "gpt-oss" in mod or "deepseek-r1" in mod or mod.startswith(("o1", "o3"))
    supports_json_mode = not ("gpt-oss" in mod or "gemini" in mod)

    eff_ctx = int(context_window)
    eff_res = int(reserved_response_tokens)
    groq_tpm: int | None = None
    groq_otpm: int | None = None

    if is_groq:
        eff_ctx = min(eff_ctx, 11_000)
        eff_res = min(eff_res, 1500)
        groq_tpm = 7800
        if "qwen" in mod:
            groq_otpm = 950
    elif is_local_ollama:
        eff_ctx = min(eff_ctx, 8192)

    return ModelCapabilities(
        provider=prov or ("groq" if is_groq else ("ollama" if is_local_ollama else "openai")),
        model=model,
        effective_context_window=eff_ctx,
        effective_reserved_tokens=eff_res,
        use_sse_streaming=is_local_ollama,
        supports_json_object_mode=supports_json_mode,
        groq_tpm_ceiling=groq_tpm,
        groq_otpm_cap=groq_otpm,
        is_reasoning_model=is_reasoning,
    )


def compute_effective_max_tokens(
    caps: ModelCapabilities,
    requested_max_tokens: int,
    *,
    api_messages: Sequence[Mapping[str, Any]],
    tools_payload: Sequence[Mapping[str, Any]],
    owns_client: bool = True,
) -> int:
    if caps.groq_otpm_cap is not None:
        return min(int(requested_max_tokens), caps.groq_otpm_cap)

    if caps.groq_tpm_ceiling is not None:
        payload_chars = len(json.dumps(api_messages, ensure_ascii=False)) + len(
            json.dumps(tools_payload, ensure_ascii=False)
        )
        est_input_tokens = (payload_chars // 4) + 250
        groq_cap = max(1536, min(4096, caps.groq_tpm_ceiling - est_input_tokens))
        return groq_cap if caps.is_reasoning_model else min(int(requested_max_tokens), groq_cap)

    if owns_client and tools_payload:
        return max(int(requested_max_tokens), 8192)
    return int(requested_max_tokens)
