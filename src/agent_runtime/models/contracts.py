from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from agent_runtime.contracts.artifacts import ArtifactKind


class ModelModality(StrEnum):
    text = "text"
    image = "image"
    audio = "audio"
    video = "video"
    embedding = "embedding"
    json = "json"
    binary = "binary"


@dataclass(frozen=True)
class GeneratedMediaBlob:
    kind: ArtifactKind
    mime_type: str
    extension: str
    data: bytes
    filename_hint: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelInferRequest:
    driver: str
    model: str
    task: str
    endpoint: str | None
    params: Mapping[str, Any]
    input_data: Any
    secret_value: str | None = None
    allowed_hosts: frozenset[str] = frozenset()
    workspace_dir: Path | None = None
    timeout_seconds: float = 180.0


@dataclass(frozen=True)
class ModelInferResult:
    output: Any
    blobs: tuple[GeneratedMediaBlob, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelDriver(Protocol):
    name: str
    supported_modalities: frozenset[ModelModality]

    async def infer(self, req: ModelInferRequest) -> ModelInferResult: ...
