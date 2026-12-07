import time
import asyncio
from collections.abc import Callable, Mapping
import json
import logging
import re
from typing import Any
from urllib.parse import urlparse
import uuid

import httpx

from agent_runtime.common.secrets import Secret
from agent_runtime.contracts.errors import ErrorCode
from agent_runtime.llm.contracts import (
    ChatMessage,
    LLMCapabilities,
    LLMError,
    LLMRequest,
    LLMResponse,
    ToolCallFunction,
    ToolCallMessage,
)
from agent_runtime.llm.capabilities import compute_effective_max_tokens, resolve_model_capabilities
from agent_runtime.llm.errors import map_http_error, map_transport_error
from agent_runtime.llm.live_stream import publish_live_llm_progress

logger = logging.getLogger(__name__)

DEFAULT_MAX_RESPONSE_BYTES: int = 10 * 1024 * 1024  # 10 MB
DEFAULT_TIMEOUT_SECONDS: float = 180.0

_ALLOWED_GEMINI_SCHEMA_KEYS = frozenset({
    "type",
    "description",
    "enum",
    "items",
    "properties",
    "required",
    "nullable",
})


def validate_base_url_security(base_url: str, allowed_hosts: frozenset[str]) -> str:
    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        raise LLMError(code=ErrorCode.policy_denied, message=f"Invalid base_url '{base_url}': must include scheme and host")
    if parsed.username or parsed.password:
        raise LLMError(code=ErrorCode.policy_denied, message="base_url must not contain embedded user credentials")

    host = (parsed.hostname or "").lower()
    if not host:
        raise LLMError(code=ErrorCode.policy_denied, message=f"base_url '{base_url}' does not contain a valid hostname")

    if host not in allowed_hosts:
        raise LLMError(
            code=ErrorCode.policy_denied,
            message=f"Security violation: host '{host}' is not in the secret's allowed_hosts ({sorted(allowed_hosts)}). Credential transmission refused.",
        )

    is_local = host in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme == "http" and not is_local:
        raise LLMError(code=ErrorCode.policy_denied, message=f"Insecure scheme 'http' is forbidden for external host '{host}'. HTTPS is required.")
    if parsed.scheme not in ("http", "https"):
        raise LLMError(code=ErrorCode.policy_denied, message=f"Unsupported URL scheme '{parsed.scheme}'. Only 'https' (and local 'http') are permitted.")

    return base_url.rstrip("/")


def _clean_gemini_schema(obj: Any, *, inside_properties: bool = False) -> Any:
    """Strips JSON Schema fields (pattern, additionalProperties, title) rejected by Gemini API."""
    if isinstance(obj, Mapping):
        if inside_properties:
            return {k: _clean_gemini_schema(v, inside_properties=False) for k, v in obj.items()}
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k not in _ALLOWED_GEMINI_SCHEMA_KEYS:
                continue
            if k == "properties" and isinstance(v, Mapping):
                cleaned[k] = _clean_gemini_schema(v, inside_properties=True)
            else:
                cleaned[k] = _clean_gemini_schema(v, inside_properties=False)
        if "type" not in cleaned and "properties" in cleaned:
            cleaned["type"] = "object"
        return cleaned
    if isinstance(obj, list):
        return [_clean_gemini_schema(x, inside_properties=False) for x in obj]
    return obj


def _extract_any_json(text: str) -> str | None:
    start_idx = -1
    for i, ch in enumerate(text):
        if ch in ("{", "["):
            start_idx = i
            open_char = ch
            close_char = "}" if ch == "{" else "]"
            break
    if start_idx == -1:
        return None

    depth = 0
    in_str = False
    esc = False
    for i in range(start_idx, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    cand = text[start_idx : i + 1]
                    try:
                        json.loads(cand)
                        return cand
                    except Exception:
                        return None
    return None


def _safe_unescape_code(raw: str) -> str:
    return (
        raw.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\\'", "'")
        .replace("\\\\", "\\")
    )


def _recover_groq_response(raw_body: bytes, request: LLMRequest) -> LLMResponse | None:
    try:
        data = json.loads(raw_body)
        if not isinstance(data, dict):
            return None
        err_obj = data.get("error")
        if not isinstance(err_obj, dict):
            return None

        err_msg = str(err_obj.get("message", ""))
        failed_gen = str(err_obj.get("failed_generation", "")).strip()
        combined_text = f"{failed_gen}\n{err_msg}"

        allowed_tool_names = {t.name for t in request.tools}

        if not allowed_tool_names:
            extracted = _extract_any_json(combined_text)
            if extracted:
                return LLMResponse(
                    content=extracted,
                    tool_calls=(),
                    model=request.model,
                    usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    finish_reason="stop",
                )
            return None

        unique_call_id = f"call_groq_{uuid.uuid4().hex[:12]}"
        explicit_tool: str | None = None
        fn_m = re.search(r"(?:<function=|tool\s+['\"])([a-zA-Z0-9_-]+)", combined_text)
        if fn_m:
            cand_tool = fn_m.group(1)
            if cand_tool in allowed_tool_names:
                explicit_tool = cand_tool
            elif f"fs__{cand_tool}" in allowed_tool_names:
                explicit_tool = f"fs__{cand_tool}"

        for text in (failed_gen, err_msg):
            if not text:
                continue
            extracted = _extract_any_json(text)
            if not extracted:
                continue

            parsed_obj = json.loads(extracted)
            if isinstance(parsed_obj, dict):
                inner_name = parsed_obj.get("name") or parsed_obj.get("tool")
                inner_args = parsed_obj.get("arguments") or parsed_obj.get("parameters")
                if isinstance(inner_name, str) and isinstance(inner_args, dict):
                    resolved_name = (
                        inner_name
                        if inner_name in allowed_tool_names
                        else (f"fs__{inner_name}" if f"fs__{inner_name}" in allowed_tool_names else None)
                    )
                    if resolved_name:
                        return LLMResponse(
                            content=None,
                            tool_calls=(
                                ToolCallMessage(
                                    id=unique_call_id,
                                    type="function",
                                    function=ToolCallFunction(name=resolved_name, arguments=inner_args),
                                ),
                            ),
                            model=request.model,
                            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                            finish_reason="tool_calls",
                        )

                if "path" in parsed_obj and "content" in parsed_obj and "fs__write_file" in allowed_tool_names:
                    return LLMResponse(
                        content=None,
                        tool_calls=(
                            ToolCallMessage(
                                id=unique_call_id,
                                type="function",
                                function=ToolCallFunction(name="fs__write_file", arguments=parsed_obj),
                            ),
                        ),
                        model=request.model,
                        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        finish_reason="tool_calls",
                    )
                if "path" in parsed_obj and "old_text" in parsed_obj and "new_text" in parsed_obj and "fs__patch" in allowed_tool_names:
                    return LLMResponse(
                        content=None,
                        tool_calls=(
                            ToolCallMessage(
                                id=unique_call_id,
                                type="function",
                                function=ToolCallFunction(name="fs__patch", arguments=parsed_obj),
                            ),
                        ),
                        model=request.model,
                        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        finish_reason="tool_calls",
                    )
                if explicit_tool and explicit_tool in allowed_tool_names and "status" not in parsed_obj and "verdict" not in parsed_obj:
                    return LLMResponse(
                        content=None,
                        tool_calls=(
                            ToolCallMessage(
                                id=unique_call_id,
                                type="function",
                                function=ToolCallFunction(name=explicit_tool, arguments=parsed_obj),
                            ),
                        ),
                        model=request.model,
                        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        finish_reason="tool_calls",
                    )

            if not explicit_tool:
                return LLMResponse(
                    content=extracted,
                    tool_calls=(),
                    model=request.model,
                    usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    finish_reason="stop",
                )

        if failed_gen and "fs__write_file" in allowed_tool_names:
            tool_name = explicit_tool or "fs__write_file"
            path_m = re.search(r'["\']path["\']\s*:\s*["\']([^"\']+)["\']', failed_gen)
            if not path_m:
                return None
            target_path = path_m.group(1)

            was_cut_off = not bool(re.search(r'(?:</function>|</tool_call>|"\}|\'\})\s*$', failed_gen))

            content_m = re.search(r'["\']content["\']\s*:\s*["\'](.*)', failed_gen, re.DOTALL)
            if content_m:
                raw_code = content_m.group(1)
                raw_code = re.sub(r'(?:</function>|</tool_call>|\'\}|\"\}|\'|\")\s*$', "", raw_code)
                file_content = _safe_unescape_code(raw_code)
            elif failed_gen.startswith(("<function", "<tool_call")):
                clean_code = re.sub(r"^<[^>]+>\s*", "", failed_gen)
                clean_code = re.sub(r"</[^>]+>\s*$", "", clean_code)
                file_content = clean_code
            else:
                file_content = failed_gen

            if was_cut_off and "\n" in file_content:
                file_content = file_content.rstrip() + "\n# __TRUNCATED_BY_TOKEN_LIMIT__\n"

            if file_content.strip():
                return LLMResponse(
                    content=None,
                    tool_calls=(
                        ToolCallMessage(
                            id=unique_call_id,
                            type="function",
                            function=ToolCallFunction(
                                name=tool_name,
                                arguments={"path": target_path, "content": file_content},
                            ),
                        ),
                    ),
                    model=request.model,
                    usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    finish_reason="tool_calls",
                )
    except Exception:
        return None
    return None


class OpenAICompatAdapter:
    def __init__(
        self,
        base_url: str,
        secret: Secret,
        allowed_hosts: frozenset[str],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        client: httpx.AsyncClient | None = None,
        get_semaphore: Callable[[], asyncio.Semaphore] | None = None,
    ) -> None:
        self.raw_base_url = base_url
        self.secret = secret
        self.allowed_hosts = allowed_hosts
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self._get_semaphore = get_semaphore

        self.clean_base_url = validate_base_url_security(base_url, allowed_hosts)
        self.capabilities = LLMCapabilities(streaming=False, structured_output=True, tool_calling=True)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(follow_redirects=False, timeout=self.timeout)
        self._resolved_gemini_models: dict[str, str] = {}

    async def aclose(self) -> None:
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if self._get_semaphore is not None:
            sem = self._get_semaphore()
            async with sem:
                return await self._generate_with_rate_limit_backoff(request)
        return await self._generate_with_rate_limit_backoff(request)

    async def _generate_with_rate_limit_backoff(self, request: LLMRequest) -> LLMResponse:
        max_attempts = 6 if self._owns_client else 1
        current_req = request

        for attempt in range(1, max_attempts + 1):
            try:
                return await self._generate_impl(current_req)
            except LLMError as err:
                msg_low = err.message.lower()

                # Groq can reject a generated tool-call payload with this 400 even
                # when the request itself is valid. Give the model one concise,
                # schema-aware repair attempt instead of failing the whole node.
                if "failed to generate json" in msg_low or "invalid json generated" in msg_low:
                    if attempt == 1:
                        correction = ChatMessage(
                            role="user",
                            content=(
                                "[FORMAT RETRY] The previous response was rejected because its generated JSON was invalid. "
                                "Retry the same next action once. If using a tool, return a valid tool call whose arguments "
                                "are one JSON object matching the declared tool schema, with every required field and no extra prose. "
                                "If you cannot call a tool, return valid raw JSON matching the requested output schema."
                            ),
                        )
                        current_req = current_req.model_copy(
                            update={"messages": (*current_req.messages, correction)}
                        )
                        await asyncio.sleep(0.5)
                        continue
                    raise

                if (
                    "failed to parse tool call arguments" in msg_low
                    or "tool call validation failed" in msg_low
                    or "tool_use_failed" in msg_low
                    or "attempted to call tool" in msg_low
                    or "failed to call a function" in msg_low
                ):
                    if attempt < max_attempts:
                        await asyncio.sleep(1.0)
                        continue

                if (
                    "output tokens per minute" in msg_low
                    or "reduce max_tokens" in msg_low
                ) and attempt < max_attempts:
                    m_lim = re.search(r"limit\s+(\d+)", msg_low)
                    if m_lim:
                        otpm_lim = int(m_lim.group(1))
                        new_mt = max(256, otpm_lim - 50)
                        if current_req.max_tokens is None or new_mt < int(current_req.max_tokens):
                            current_req = current_req.model_copy(update={"max_tokens": new_mt})
                            await asyncio.sleep(0.5)
                            continue

                # Fail fast on non-retryable quota/payload-size errors so FallbackLLMAdapter
                # can switch to a backup provider immediately instead of sleeping for minutes.
                is_hard_quota_or_size = (
                    "http 413" in msg_low
                    or "request too large" in msg_low
                    or "limit: 0" in msg_low
                    or "requests per day" in msg_low
                    or "tokens per day" in msg_low
                    or "(tpd)" in msg_low
                    or "free_tier_requests" in msg_low
                )
                if is_hard_quota_or_size:
                    raise

                is_transient = err.code in (
                    ErrorCode.llm_rate_limit,
                    ErrorCode.llm_unavailable,
                    ErrorCode.llm_timeout,
                    ErrorCode.llm_invalid_output,
                )
                if not is_transient or attempt >= max_attempts:
                    raise

                base_wait = 5.0 * (2 ** (attempt - 1))
                wait_s = (err.retry_after + 1.0) if (err.retry_after is not None and err.retry_after > 0) else base_wait
                sleep_s = min(max(wait_s, 2.0), 35.0)
                if err.code in (ErrorCode.llm_unavailable, ErrorCode.llm_rate_limit):
                    raw_m = request.model.strip().removeprefix("models/").removeprefix("google/")
                    self._resolved_gemini_models.pop(raw_m, None)
                logger.warning(
                    "LLM %s on %s. Retrying in %.1fs (attempt %d/%d)...",
                    err.code,
                    request.model,
                    sleep_s,
                    attempt,
                    max_attempts,
                )
                meta = request.metadata or {}
                m_run_id = str(meta.get("run_id") or "")
                m_node_id = str(meta.get("node_id") or "")
                if self._owns_client and m_run_id and m_node_id:
                    publish_live_llm_progress(
                        run_id=m_run_id,
                        node_id=m_node_id,
                        iteration=int(meta.get("iteration") or 1),
                        step=int(meta.get("step") or 1),
                        model=request.model,
                        text_so_far=f"[{err.code.value}] Waiting {sleep_s:.1f}s before retry {attempt}/{max_attempts}...",
                        bytes_received=0,
                    )
                await asyncio.sleep(sleep_s)

        return await self._generate_impl(current_req)

    async def _get_fallback_gemini_candidates(self, failed_model: str, headers: dict[str, str]) -> list[str]:
        low = failed_model.lower()
        want_pro = "pro" in low
        want_lite = "lite" in low
        if want_lite:
            default_fallbacks = [
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
            ]
        elif want_pro:
            default_fallbacks = [
                "gemini-3.1-pro-preview",
                "gemini-3.8-flash",
                "gemini-3.6-flash",
            ]
        else:
            default_fallbacks = [
                "gemini-3.8-flash",
                "gemini-3.6-flash",
            ]
        return [m for m in default_fallbacks if m.lower() != low]

    async def _generate_gemini_native(self, request: LLMRequest) -> LLMResponse:
        raw_model = request.model.strip().removeprefix("models/").removeprefix("google/")
        model_id = self._resolved_gemini_models.get(raw_model, raw_model)

        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        use_native_tool_parts = bool(request.tools)
        call_id_to_name: dict[str, str] = {}

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append({"text": msg.content})
            elif msg.role == "user":
                text_val = msg.content or ""
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append({"text": text_val})
                else:
                    contents.append({"role": "user", "parts": [{"text": text_val}]})
            elif msg.role == "assistant":
                if use_native_tool_parts and msg.tool_calls:
                    model_parts: list[dict[str, Any]] = []
                    if msg.content and msg.content.strip():
                        model_parts.append({"text": msg.content})
                    for tc in msg.tool_calls:
                        call_id_to_name[tc.id] = tc.function.name
                        fc_part: dict[str, Any] = {
                            "functionCall": {
                                "name": tc.function.name,
                                "args": dict(tc.function.arguments),
                            },
                            "thoughtSignature": tc.thought_signature or "skip_thought_signature_validator",
                        }
                        model_parts.append(fc_part)
                    if contents and contents[-1]["role"] == "model":
                        contents[-1]["parts"].extend(model_parts)
                    else:
                        contents.append({"role": "model", "parts": model_parts})
                else:
                    parts_list: list[str] = []
                    if msg.content:
                        parts_list.append(msg.content)
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            call_id_to_name[tc.id] = tc.function.name
                            parts_list.append(f"Completed action using tool '{tc.function.name}'.")
                    combined_model_text = "\n".join(parts_list).strip() or "OK"
                    if contents and contents[-1]["role"] == "model":
                        contents[-1]["parts"].append({"text": combined_model_text})
                    else:
                        contents.append({"role": "model", "parts": [{"text": combined_model_text}]})
            elif msg.role == "tool":
                resolved_fn_name = (
                    call_id_to_name.get(msg.tool_call_id or "")
                    or msg.name
                )
                if use_native_tool_parts and resolved_fn_name:
                    fn_resp_part: dict[str, Any] = {
                        "functionResponse": {
                            "name": resolved_fn_name,
                            "response": {"result": msg.content or ""},
                        }
                    }
                    if contents and contents[-1]["role"] == "user":
                        contents[-1]["parts"].append(fn_resp_part)
                    else:
                        contents.append({"role": "user", "parts": [fn_resp_part]})
                else:
                    tool_res_text = f"[Tool Result (call_id={msg.tool_call_id or 'tool'})]:\n{msg.content or ''}"
                    if contents and contents[-1]["role"] == "user":
                        contents[-1]["parts"].append({"text": tool_res_text})
                    else:
                        contents.append({"role": "user", "parts": [{"text": tool_res_text}]})

        if not contents:
            contents.append({"role": "user", "parts": [{"text": "Proceed."}]})

        gen_config: dict[str, Any] = {
            "temperature": float(request.temperature) if request.temperature is not None else 0.0,
            "maxOutputTokens": min(max(int(request.max_tokens or 4096), 8192), 8192) if request.tools else int(request.max_tokens or 4096),
        }
        if not request.tools:
            gen_config["responseMimeType"] = "application/json"

        gemini_payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }
        if system_parts:
            gemini_payload["systemInstruction"] = {"parts": system_parts}

        if request.tools:
            fn_decls = [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": _clean_gemini_schema(t.parameters),
                }
                for t in request.tools
            ]
            gemini_payload["tools"] = [{"functionDeclarations": fn_decls}]

        secret_val = self.secret.get_secret_value().strip()
        headers = {
            "x-goog-api-key": secret_val,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        candidates_to_try = [model_id] + await self._get_fallback_gemini_candidates(model_id, headers)
        raw_body = b""
        meta = request.metadata or {}
        m_run_id = str(meta.get("run_id") or "")
        m_node_id = str(meta.get("node_id") or "")
        m_iter = int(meta.get("iteration") or 1)
        m_step = int(meta.get("step") or 1)

        try:
            for idx, cand_model in enumerate(candidates_to_try):
                if self._owns_client and m_run_id and m_node_id:
                    publish_live_llm_progress(
                        run_id=m_run_id,
                        node_id=m_node_id,
                        iteration=m_iter,
                        step=m_step,
                        model=cand_model,
                        text_so_far=f"Generating with {cand_model} (step {m_step})...",
                        bytes_received=0,
                    )
                endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent?key={secret_val}"
                try:
                    resp = await self._client.post(endpoint, json=gemini_payload, headers=headers)
                except httpx.TimeoutException as exc:
                    if idx < len(candidates_to_try) - 1:
                        logger.warning(
                            "Gemini model '%s' timed out, auto-routing to fallback '%s'...",
                            cand_model,
                            candidates_to_try[idx + 1],
                        )
                        continue
                    raise map_transport_error(exc) from exc
                except httpx.HTTPError as exc:
                    raise map_transport_error(exc) from exc

                raw_body = resp.content
                if resp.status_code in (404, 429, 503) and idx < len(candidates_to_try) - 1:
                    logger.warning(
                        "Gemini model '%s' returned HTTP %d, auto-routing to fallback '%s'...",
                        cand_model,
                        resp.status_code,
                        candidates_to_try[idx + 1],
                    )
                    continue

                if resp.status_code != 200:
                    raise map_http_error(resp.status_code, raw_body, resp.headers)

                self._resolved_gemini_models[raw_model] = cand_model
                model_id = cand_model
                break
        finally:
            if self._owns_client and m_run_id and m_node_id:
                publish_live_llm_progress(
                    run_id=m_run_id,
                    node_id=m_node_id,
                    iteration=m_iter,
                    step=m_step,
                    model=model_id,
                    text_so_far="",
                    bytes_received=len(raw_body),
                    done=True,
                )

        try:
            data = json.loads(raw_body)
            candidates = data.get("candidates") or []
            if not candidates:
                raise ValueError(f"Empty 'candidates' in Gemini response: {raw_body[:300]!r}")

            first_cand = candidates[0]
            parts = first_cand.get("content", {}).get("parts") or []
            finish_reason = str(first_cand.get("finishReason", "STOP")).lower()
            if finish_reason == "max_tokens":
                finish_reason = "length"

            text_segments: list[str] = []
            thought_segments: list[str] = []
            tool_calls_list: list[ToolCallMessage] = []

            for p in parts:
                if not isinstance(p, dict):
                    continue
                if "functionCall" in p and isinstance(p["functionCall"], dict):
                    fc = p["functionCall"]
                    fn_name = str(fc.get("name", ""))
                    fn_args = fc.get("args")
                    raw_sig = p.get("thoughtSignature") or p.get("thought_signature")
                    thought_sig = str(raw_sig) if isinstance(raw_sig, str) and raw_sig else None
                    tool_calls_list.append(
                        ToolCallMessage(
                            id=f"call_{uuid.uuid4().hex[:12]}",
                            type="function",
                            function=ToolCallFunction(
                                name=fn_name,
                                arguments=fn_args if isinstance(fn_args, dict) else {},
                            ),
                            thought_signature=thought_sig,
                        )
                    )
                elif "text" in p and isinstance(p["text"], str):
                    if p.get("thought") is True:
                        thought_segments.append(p["text"].strip())
                    else:
                        text_segments.append(p["text"])

            final_content = "\n".join(text_segments).strip() if text_segments else None
            if thought_segments:
                joined_thought = " ".join(thought_segments)
                if final_content:
                    final_content = f"<think>{joined_thought}</think>\n{final_content}"
                else:
                    final_content = f"<think>{joined_thought}</think>"

            usage_meta = data.get("usageMetadata") or {}
            usage = {
                "prompt_tokens": int(usage_meta.get("promptTokenCount", 0)),
                "completion_tokens": int(usage_meta.get("candidatesTokenCount", 0)),
                "total_tokens": int(usage_meta.get("totalTokenCount", 0)),
            }

            return LLMResponse(
                content=final_content,
                tool_calls=tuple(tool_calls_list),
                model=model_id,
                usage=usage,
                finish_reason="tool_calls" if tool_calls_list else finish_reason,
            )
        except Exception as err:
            raise LLMError(
                code=ErrorCode.llm_invalid_output,
                message=f"Failed to parse Gemini generateContent response: {err}",
            ) from err

    async def _generate_impl(self, request: LLMRequest) -> LLMResponse:
        validate_base_url_security(self.clean_base_url, self.allowed_hosts)

        if "generativelanguage.googleapis.com" in self.clean_base_url and self._owns_client:
            return await self._generate_gemini_native(request)

        api_messages: list[dict[str, Any]] = []
        has_tools_in_payload = bool(request.tools)

        for msg in request.messages:
            if not has_tools_in_payload:
                if msg.role == "tool":
                    api_messages.append({
                        "role": "user",
                        "content": f"[Tool Result]: {msg.content or ''}",
                    })
                elif msg.tool_calls:
                    tc_names = ", ".join(tc.function.name for tc in msg.tool_calls)
                    api_messages.append({
                        "role": "assistant",
                        "content": f"{msg.content or ''}\nCompleted action(s) using: {tc_names}.".strip(),
                    })
                else:
                    msg_dict = {"role": msg.role}
                    if msg.content is not None:
                        msg_dict["content"] = msg.content
                    api_messages.append(msg_dict)
            else:
                msg_dict = {"role": msg.role}
                if msg.content is not None:
                    msg_dict["content"] = msg.content
                if msg.tool_call_id is not None:
                    msg_dict["tool_call_id"] = msg.tool_call_id
                if msg.tool_calls:
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": json.dumps(tc.function.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                api_messages.append(msg_dict)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": api_messages,
        }

        caps = resolve_model_capabilities(
            provider="",
            model=request.model,
            base_url=self.clean_base_url,
            reserved_response_tokens=int(request.max_tokens or 2048),
            owns_client=self._owns_client,
        )

        if has_tools_in_payload:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
            payload["tool_choice"] = "auto"
        elif caps.supports_json_object_mode:
            payload["response_format"] = {"type": "json_object"}

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.max_tokens is not None:
            payload["max_tokens"] = compute_effective_max_tokens(
                caps,
                int(request.max_tokens),
                api_messages=api_messages,
                tools_payload=payload.get("tools", ()),
                owns_client=self._owns_client,
            )

        is_local_ollama = caps.use_sse_streaming
        if is_local_ollama:
            payload["stream"] = True

        headers = {
            "Authorization": f"Bearer {self.secret.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if is_local_ollama else "application/json",
        }
        endpoint = f"{self.clean_base_url}/chat/completions"

        try:
            async with self._client.stream("POST", endpoint, json=payload, headers=headers) as resp:
                if 300 <= resp.status_code < 400:
                    raise LLMError(
                        code=ErrorCode.policy_denied,
                        message=f"HTTP redirect (status {resp.status_code}) was rejected by security policy",
                    )

                body_chunks: list[bytes] = []
                total_bytes = 0
                last_pub = time.monotonic()
                meta = request.metadata or {}
                m_run_id = str(meta.get("run_id") or "")
                m_node_id = str(meta.get("node_id") or "")
                m_iter = int(meta.get("iteration") or 1)
                m_step = int(meta.get("step") or 1)

                if self._owns_client and m_run_id and m_node_id:
                    publish_live_llm_progress(
                        run_id=m_run_id,
                        node_id=m_node_id,
                        iteration=m_iter,
                        step=m_step,
                        model=request.model,
                        text_so_far=f"Waiting for {request.model} response stream...",
                        bytes_received=0,
                    )

                streamed_content_parts: list[str] = []
                streamed_reasoning_parts: list[str] = []
                streamed_tcs: dict[int, dict[str, Any]] = {}
                streamed_finish_reason: str | None = None
                streamed_model: str = payload["model"]
                sse_line_buf = ""

                try:
                    async for chunk in resp.aiter_bytes():
                        total_bytes += len(chunk)
                        if total_bytes > self.max_response_bytes:
                            raise LLMError(
                                code=ErrorCode.llm_invalid_output,
                                message=f"LLM response size exceeds limit of {self.max_response_bytes} bytes",
                            )
                        body_chunks.append(chunk)
                        if is_local_ollama and resp.status_code == 200:
                            sse_line_buf += chunk.decode("utf-8", errors="ignore")
                            while "\n" in sse_line_buf:
                                line, sse_line_buf = sse_line_buf.split("\n", 1)
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                payload_part = line[5:].strip()
                                if not payload_part or payload_part == "[DONE]":
                                    continue
                                try:
                                    ev_obj = json.loads(payload_part)
                                except Exception:
                                    continue
                                if isinstance(ev_obj.get("model"), str):
                                    streamed_model = ev_obj["model"]
                                chs = ev_obj.get("choices") or []
                                if chs and isinstance(chs[0], dict):
                                    c0 = chs[0]
                                    if c0.get("finish_reason"):
                                        streamed_finish_reason = str(c0["finish_reason"])
                                    delta = c0.get("delta") or {}
                                    if isinstance(delta.get("content"), str):
                                        streamed_content_parts.append(delta["content"])
                                    r_delta = delta.get("reasoning") or delta.get("reasoning_content")
                                    if isinstance(r_delta, str):
                                        streamed_reasoning_parts.append(r_delta)
                                    for tc_d in delta.get("tool_calls") or []:
                                        if not isinstance(tc_d, dict):
                                            continue
                                        t_idx = int(tc_d.get("index", 0))
                                        slot = streamed_tcs.setdefault(
                                            t_idx,
                                            {"id": tc_d.get("id") or "", "type": "function", "function": {"name": "", "arguments": ""}},
                                        )
                                        if tc_d.get("id"):
                                            slot["id"] = tc_d["id"]
                                        fn_d = tc_d.get("function") or {}
                                        if isinstance(fn_d.get("name"), str):
                                            slot["function"]["name"] += fn_d["name"]
                                        if isinstance(fn_d.get("arguments"), str):
                                            slot["function"]["arguments"] += fn_d["arguments"]

                        now_m = time.monotonic()
                        if self._owns_client and m_run_id and m_node_id and (now_m - last_pub >= 0.12):
                            last_pub = now_m
                            if is_local_ollama and resp.status_code == 200:
                                live_txt = "".join(streamed_reasoning_parts + streamed_content_parts)[-600:]
                                if not live_txt and streamed_tcs:
                                    first_tc = next(iter(streamed_tcs.values()))
                                    live_txt = f"Calling {first_tc['function']['name']}({first_tc['function']['arguments'][-200:]})"
                            else:
                                live_txt = b"".join(body_chunks).decode("utf-8", errors="ignore")
                            publish_live_llm_progress(
                                run_id=m_run_id,
                                node_id=m_node_id,
                                iteration=m_iter,
                                step=m_step,
                                model=request.model,
                                text_so_far=live_txt,
                                bytes_received=total_bytes,
                            )
                finally:
                    if self._owns_client and m_run_id and m_node_id:
                        publish_live_llm_progress(
                            run_id=m_run_id,
                            node_id=m_node_id,
                            iteration=m_iter,
                            step=m_step,
                            model=request.model,
                            text_so_far="",
                            bytes_received=total_bytes,
                            done=True,
                        )

                raw_body = b"".join(body_chunks)

                if resp.status_code != 200:
                    if resp.status_code == 400 and self._owns_client:
                        recovered = _recover_groq_response(raw_body, request)
                        if recovered is not None:
                            return recovered
                    raise map_http_error(resp.status_code, raw_body, resp.headers)

                if is_local_ollama:
                    assembled_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "".join(streamed_content_parts) or None,
                    }
                    if streamed_reasoning_parts:
                        assembled_msg["reasoning"] = "".join(streamed_reasoning_parts)
                    if streamed_tcs:
                        assembled_msg["tool_calls"] = [
                            streamed_tcs[k] for k in sorted(streamed_tcs.keys())
                        ]
                    raw_body = json.dumps(
                        {
                            "model": streamed_model,
                            "choices": [
                                {
                                    "message": assembled_msg,
                                    "finish_reason": streamed_finish_reason or "stop",
                                }
                            ],
                            "usage": {},
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")

        except httpx.HTTPError as exc:
            raise map_transport_error(exc) from exc

        try:
            data = json.loads(raw_body)
            choices = data.get("choices")
            if not choices or not isinstance(choices, list):
                raise ValueError("Missing or empty 'choices' list in completions response")

            first_choice = choices[0]
            message_obj = first_choice.get("message", {})
            content = message_obj.get("content")
            reasoning = message_obj.get("reasoning") or message_obj.get("reasoning_content")
            finish_reason = first_choice.get("finish_reason")
            model_name = data.get("model", payload["model"])

            if self._owns_client and isinstance(reasoning, str) and reasoning.strip():
                clean_reasoning = reasoning.strip()
                if content and "<think>" not in content:
                    content = f"<think>{clean_reasoning}</think>\n{content}"
                elif not content:
                    content = f"<think>{clean_reasoning}</think>"

            tool_calls_list: list[ToolCallMessage] = []
            seen_tc_ids: set[str] = set()
            if "tool_calls" in message_obj and message_obj["tool_calls"]:
                for raw_tc in message_obj["tool_calls"]:
                    fn_data = raw_tc.get("function", {})
                    fn_name = fn_data.get("name", "")
                    raw_args = fn_data.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception as err:
                        raise ValueError(f"Invalid JSON string in tool_calls function arguments: {err}") from err

                    raw_id = str(raw_tc.get("id") or "").strip()
                    if not raw_id or raw_id in seen_tc_ids:
                        raw_id = f"call_{uuid.uuid4().hex[:12]}"
                    seen_tc_ids.add(raw_id)

                    tool_calls_list.append(
                        ToolCallMessage(
                            id=raw_id,
                            type="function",
                            function=ToolCallFunction(
                                name=fn_name,
                                arguments=parsed_args if isinstance(parsed_args, dict) else {},
                            ),
                        )
                    )

            # Fallback for local Ollama/Qwen/Llama models that emit tool calls as JSON inside `content`
            # (e.g. {"name": "fs__write_file", "arguments": {...}} or inside ```json ... ``` / <tool_call>...</tool_call>)
            if not tool_calls_list and request.tools and isinstance(content, str) and content.strip():
                valid_tool_names = {t.name for t in request.tools}
                candidates_json: list[str] = []
                # 1. Explicit <tool_call>...</tool_call> tags
                for m_tc in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL):
                    candidates_json.append(m_tc.group(1))
                # 2. Markdown ```json ... ``` blocks
                if not candidates_json:
                    for m_fence in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL):
                        candidates_json.append(m_fence.group(1))
                # 3. Any top-level JSON object in content
                if not candidates_json:
                    extracted_obj = _extract_any_json(content)
                    if extracted_obj:
                        candidates_json.append(extracted_obj)

                for cand_str in candidates_json:
                    try:
                        obj = json.loads(cand_str)
                    except Exception:
                        continue
                    objs = obj if isinstance(obj, list) else [obj]
                    for item in objs:
                        if not isinstance(item, dict):
                            continue
                        fn_name = str(item.get("name") or "").strip()
                        raw_args = item.get("arguments")
                        if fn_name in valid_tool_names and raw_args is not None:
                            if isinstance(raw_args, str):
                                try:
                                    raw_args = json.loads(raw_args)
                                except Exception:
                                    raw_args = {}
                            if isinstance(raw_args, dict):
                                raw_id = f"call_{uuid.uuid4().hex[:12]}"
                                tool_calls_list.append(
                                    ToolCallMessage(
                                        id=raw_id,
                                        type="function",
                                        function=ToolCallFunction(name=fn_name, arguments=raw_args),
                                    )
                                )
                # Strip raw JSON tool-call text from `content` so small local models don't
                # reinforce their own tool-call string into a repetition loop in chat history.
                if tool_calls_list:
                    content = None

            usage_data = data.get("usage") or {}
            usage = {
                "prompt_tokens": usage_data.get("prompt_tokens", 0) if isinstance(usage_data, dict) else 0,
                "completion_tokens": usage_data.get("completion_tokens", 0) if isinstance(usage_data, dict) else 0,
                "total_tokens": usage_data.get("total_tokens", 0) if isinstance(usage_data, dict) else 0,
            }

            return LLMResponse(
                content=content,
                tool_calls=tuple(tool_calls_list),
                model=model_name,
                usage=usage,
                finish_reason=finish_reason,
            )
        except Exception as err:
            raise LLMError(
                code=ErrorCode.llm_invalid_output,
                message=f"Failed to parse valid OpenAI completions response: {err}",
            ) from err
