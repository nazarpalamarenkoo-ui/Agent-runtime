from __future__ import annotations

import asyncio
import base64
from collections.abc import Mapping
import json
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse

import httpx

from agent_runtime.contracts.artifacts import ArtifactKind
from agent_runtime.mcp.job_object import WindowsJobObject
from agent_runtime.models.contracts import (
    GeneratedMediaBlob,
    ModelDriver,
    ModelInferRequest,
    ModelInferResult,
    ModelModality,
)


def _guess_kind_and_ext(content_type: str) -> tuple[ArtifactKind, str]:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct == "image/png":
        return ArtifactKind.image, "png"
    if ct in ("image/jpeg", "image/jpg"):
        return ArtifactKind.image, "jpg"
    if ct == "image/webp":
        return ArtifactKind.image, "webp"
    if ct.startswith("image/"):
        return ArtifactKind.image, "png"
    if ct in ("audio/mpeg", "audio/mp3"):
        return ArtifactKind.audio, "mp3"
    if ct in ("audio/wav", "audio/x-wav"):
        return ArtifactKind.audio, "wav"
    if ct.startswith("audio/"):
        return ArtifactKind.audio, "wav"
    if ct == "video/mp4" or ct.startswith("video/"):
        return ArtifactKind.video, "mp4"
    return ArtifactKind.binary, "bin"


def _check_endpoint_host(endpoint: str, req: ModelInferRequest) -> None:
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid model endpoint '{endpoint}': must be http/https URL")
    if req.secret_value is not None and req.allowed_hosts:
        host = (parsed.hostname or "").lower()
        if host not in req.allowed_hosts:
            raise PermissionError(f"Endpoint host '{host}' not in secret's allowed_hosts")


def _extract_blobs_from_json(data: Any) -> list[GeneratedMediaBlob]:
    blobs: list[GeneratedMediaBlob] = []
    if not isinstance(data, Mapping):
        return blobs

    # Common base64 image fields: images: [b64,...], image_base64, b64_json, data: [{b64_json: ...}]
    for key in ("image_base64", "b64_json", "image"):
        val = data.get(key)
        if isinstance(val, str) and len(val) > 64:
            try:
                raw = base64.b64decode(val.split(",")[-1])
                blobs.append(GeneratedMediaBlob(kind=ArtifactKind.image, mime_type="image/png", extension="png", data=raw))
            except Exception:
                pass

    raw_images = data.get("images")
    if isinstance(raw_images, list):
        for idx, item in enumerate(raw_images):
            if isinstance(item, str) and len(item) > 64:
                try:
                    raw = base64.b64decode(item.split(",")[-1])
                    blobs.append(
                        GeneratedMediaBlob(
                            kind=ArtifactKind.image,
                            mime_type="image/png",
                            extension="png",
                            data=raw,
                            filename_hint=f"img_{idx}",
                        )
                    )
                except Exception:
                    pass

    raw_data_list = data.get("data")
    if isinstance(raw_data_list, list):
        for idx, item in enumerate(raw_data_list):
            if isinstance(item, Mapping) and isinstance(item.get("b64_json"), str):
                try:
                    raw = base64.b64decode(item["b64_json"])
                    blobs.append(
                        GeneratedMediaBlob(
                            kind=ArtifactKind.image,
                            mime_type="image/png",
                            extension="png",
                            data=raw,
                            filename_hint=f"gen_{idx}",
                        )
                    )
                except Exception:
                    pass
    return blobs


class CustomHttpModelDriver:
    """Generic HTTP inference driver for ANY model (JEV, JEPA, PyTorch, Diffusion, Whisper, custom API)."""

    name = "custom_http"
    supported_modalities = frozenset(ModelModality)

    async def infer(self, req: ModelInferRequest) -> ModelInferResult:
        if not req.endpoint:
            raise ValueError("custom_http driver requires 'endpoint' URL")
        _check_endpoint_host(req.endpoint, req)

        headers: dict[str, str] = {"Accept": "*/*"}
        if req.secret_value:
            headers["Authorization"] = f"Bearer {req.secret_value.strip()}"

        payload: dict[str, Any] = {
            "model": req.model,
            "task": req.task,
            "input": req.input_data,
            **dict(req.params),
        }

        async with httpx.AsyncClient(timeout=float(req.timeout_seconds), follow_redirects=True) as client:
            resp = await client.post(req.endpoint, json=payload, headers=headers)

        if resp.status_code >= 400:
            raise RuntimeError(f"Model endpoint returned HTTP {resp.status_code}: {resp.text[:500]}")

        ct = resp.headers.get("content-type", "")
        if "application/json" in ct.lower():
            data = resp.json()
            blobs = _extract_blobs_from_json(data)
            return ModelInferResult(output=data, blobs=tuple(blobs), metadata={"status_code": resp.status_code})

        if ct.lower().startswith(("image/", "audio/", "video/", "application/octet-stream")):
            kind, ext = _guess_kind_and_ext(ct)
            blob = GeneratedMediaBlob(kind=kind, mime_type=ct.split(";")[0].strip(), extension=ext, data=resp.content)
            return ModelInferResult(
                output={"status": "ok", "content_type": ct, "bytes": len(resp.content)},
                blobs=(blob,),
                metadata={"status_code": resp.status_code},
            )

        return ModelInferResult(output={"text": resp.text}, metadata={"status_code": resp.status_code})


class DiffusersHttpDriver(CustomHttpModelDriver):
    """Driver for local/remote Diffusion servers (Automatic1111, Diffusers FastAPI, Flux HTTP)."""

    name = "diffusers_http"
    supported_modalities = frozenset({ModelModality.text, ModelModality.image})


class OpenAICompatMediaDriver:
    """Driver for OpenAI-compatible multimodal endpoints (/images/generations, /embeddings, /audio/speech)."""

    name = "openai_compat"
    supported_modalities = frozenset({ModelModality.text, ModelModality.image, ModelModality.audio, ModelModality.embedding})

    async def infer(self, req: ModelInferRequest) -> ModelInferResult:
        base = (req.endpoint or "https://api.openai.com/v1").rstrip("/")
        _check_endpoint_host(base, req)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if req.secret_value:
            headers["Authorization"] = f"Bearer {req.secret_value.strip()}"

        async with httpx.AsyncClient(timeout=float(req.timeout_seconds)) as client:
            if req.task in ("image_generate", "image_edit"):
                body = {"model": req.model, "response_format": "b64_json", **dict(req.params)}
                resp = await client.post(f"{base}/images/generations", json=body, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(f"OpenAI image generation HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                blobs = _extract_blobs_from_json(data)
                return ModelInferResult(output={"created": data.get("created"), "count": len(blobs)}, blobs=tuple(blobs))

            if req.task == "embedding":
                body = {"model": req.model, "input": req.params.get("input", req.input_data)}
                resp = await client.post(f"{base}/embeddings", json=body, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(f"OpenAI embeddings HTTP {resp.status_code}: {resp.text[:400]}")
                return ModelInferResult(output=resp.json())

            if req.task == "audio_tts":
                body = {"model": req.model, **dict(req.params)}
                resp = await client.post(f"{base}/audio/speech", json=body, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(f"OpenAI TTS HTTP {resp.status_code}: {resp.text[:400]}")
                blob = GeneratedMediaBlob(kind=ArtifactKind.audio, mime_type="audio/mpeg", extension="mp3", data=resp.content)
                return ModelInferResult(output={"bytes": len(resp.content)}, blobs=(blob,))

            # Fallback to chat completions
            prompt_txt = str(req.params.get("prompt") or req.input_data or "")
            body = {"model": req.model, "messages": [{"role": "user", "content": prompt_txt}]}
            resp = await client.post(f"{base}/chat/completions", json=body, headers=headers)
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenAI compat HTTP {resp.status_code}: {resp.text[:400]}")
            return ModelInferResult(output=resp.json())


class OllamaDriver:
    """Driver for local Ollama models (text generation & embeddings)."""

    name = "ollama"
    supported_modalities = frozenset({ModelModality.text, ModelModality.embedding, ModelModality.image})

    async def infer(self, req: ModelInferRequest) -> ModelInferResult:
        base = (req.endpoint or "http://127.0.0.1:11434").rstrip("/")
        _check_endpoint_host(base, req)
        async with httpx.AsyncClient(timeout=float(req.timeout_seconds)) as client:
            if req.task == "embedding":
                body = {"model": req.model, "prompt": str(req.params.get("prompt") or req.input_data or "")}
                resp = await client.post(f"{base}/api/embeddings", json=body)
            else:
                body = {
                    "model": req.model,
                    "prompt": str(req.params.get("prompt") or req.input_data or ""),
                    "stream": False,
                    **{k: v for k, v in req.params.items() if k != "prompt"},
                }
                resp = await client.post(f"{base}/api/generate", json=body)
            if resp.status_code >= 400:
                raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:400]}")
            return ModelInferResult(output=resp.json())


class ComfyUIDriver:
    """Driver for local/remote ComfyUI workflows (/prompt -> /history -> /view)."""

    name = "comfyui"
    supported_modalities = frozenset({ModelModality.text, ModelModality.image, ModelModality.video})

    async def infer(self, req: ModelInferRequest) -> ModelInferResult:
        base = (req.endpoint or "http://127.0.0.1:8188").rstrip("/")
        _check_endpoint_host(base, req)
        workflow = req.params.get("workflow")
        if not isinstance(workflow, Mapping):
            raise ValueError("comfyui driver requires params['workflow'] dict (ComfyUI API prompt graph)")

        async with httpx.AsyncClient(timeout=float(req.timeout_seconds)) as client:
            submit = await client.post(f"{base}/prompt", json={"prompt": dict(workflow)})
            if submit.status_code >= 400:
                raise RuntimeError(f"ComfyUI /prompt HTTP {submit.status_code}: {submit.text[:400]}")
            prompt_id = str(submit.json().get("prompt_id") or "")
            if not prompt_id:
                raise RuntimeError("ComfyUI /prompt did not return prompt_id")

            deadline = asyncio.get_running_loop().time() + float(req.timeout_seconds)
            history_entry: dict[str, Any] | None = None
            while asyncio.get_running_loop().time() < deadline:
                h_resp = await client.get(f"{base}/history/{prompt_id}")
                if h_resp.status_code == 200:
                    h_data = h_resp.json()
                    if prompt_id in h_data:
                        history_entry = h_data[prompt_id]
                        break
                await asyncio.sleep(0.5)

            if history_entry is None:
                raise TimeoutError(f"ComfyUI prompt '{prompt_id}' timed out after {req.timeout_seconds}s")

            blobs: list[GeneratedMediaBlob] = []
            outputs = history_entry.get("outputs") or {}
            for node_out in outputs.values():
                if not isinstance(node_out, Mapping):
                    continue
                for img_meta in node_out.get("images") or []:
                    if not isinstance(img_meta, Mapping) or not img_meta.get("filename"):
                        continue
                    v_resp = await client.get(
                        f"{base}/view",
                        params={
                            "filename": img_meta["filename"],
                            "subfolder": img_meta.get("subfolder", ""),
                            "type": img_meta.get("type", "output"),
                        },
                    )
                    if v_resp.status_code == 200:
                        kind, ext = _guess_kind_and_ext(v_resp.headers.get("content-type", "image/png"))
                        blobs.append(
                            GeneratedMediaBlob(
                                kind=kind,
                                mime_type=v_resp.headers.get("content-type", "image/png").split(";")[0],
                                extension=ext,
                                data=v_resp.content,
                                filename_hint=str(img_meta["filename"]),
                            )
                        )
            return ModelInferResult(output={"prompt_id": prompt_id, "image_count": len(blobs)}, blobs=tuple(blobs))


def _run_python_local_model_sync(req: ModelInferRequest) -> ModelInferResult:
    script_path = str(req.params.get("script_path") or req.endpoint or "").strip()
    if not script_path:
        raise ValueError("python_local driver requires 'endpoint' or params['script_path'] pointing to a Python inference script")

    cwd = str(req.workspace_dir.resolve()) if (req.workspace_dir and req.workspace_dir.is_dir()) else None
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    job: WindowsJobObject | None = None
    try:
        proc = subprocess.Popen(
            [sys.executable, script_path],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        if sys.platform == "win32":
            try:
                job = WindowsJobObject()
                job.assign_process(proc.pid)
            except Exception:
                pass
        in_json = json.dumps(
            {"model": req.model, "task": req.task, "input": req.input_data, "params": dict(req.params)},
            ensure_ascii=False,
        )
        out_str, err_str = proc.communicate(input=in_json, timeout=float(req.timeout_seconds))
        if proc.returncode != 0:
            raise RuntimeError(f"python_local model exited {proc.returncode}: {err_str.strip()[:600]}")
        data = json.loads((out_str or "{}").strip())
        blobs = _extract_blobs_from_json(data)
        return ModelInferResult(output=data, blobs=tuple(blobs))
    finally:
        if job is not None:
            job.close()


class PythonLocalModelDriver:
    """Isolated subprocess driver for local PyTorch / ONNX / JEPA / JEV / Diffusion scripts."""

    name = "python_local"
    supported_modalities = frozenset(ModelModality)

    async def infer(self, req: ModelInferRequest) -> ModelInferResult:
        return await asyncio.to_thread(_run_python_local_model_sync, req)


class ModelRegistry:
    def __init__(self) -> None:
        self._drivers: dict[str, ModelDriver] = {}

    def register(self, driver: ModelDriver) -> None:
        self._drivers[driver.name.lower()] = driver

    def get(self, name: str) -> ModelDriver | None:
        return self._drivers.get(name.strip().lower())

    def list_drivers(self) -> list[dict[str, Any]]:
        return [
            {
                "name": d.name,
                "modalities": sorted(m.value for m in d.supported_modalities),
            }
            for d in self._drivers.values()
        ]


DEFAULT_MODEL_REGISTRY = ModelRegistry()
for _drv in (
    CustomHttpModelDriver(),
    DiffusersHttpDriver(),
    OpenAICompatMediaDriver(),
    OllamaDriver(),
    ComfyUIDriver(),
    PythonLocalModelDriver(),
):
    DEFAULT_MODEL_REGISTRY.register(_drv)
