from enum import StrEnum
from typing import Annotated

from pydantic import BeforeValidator, Field, StringConstraints

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.base import (
    JsonData,
    SafeRelativePath,
    SpecId,
    StrictInt,
    StrictModel,
    UtcDatetime,
)

Sha256Hex = Annotated[
    str,
    BeforeValidator(lambda v: v.lower() if isinstance(v, str) else v),
    StringConstraints(
        pattern=r"^[0-9a-f]{64}$",
        min_length=64,
        max_length=64,
    ),
]


class ArtifactKind(StrEnum):
    text = "text"
    json = "json"
    patch = "patch"
    file = "file"
    report = "report"
    link = "link"
    image = "image"
    audio = "audio"
    video = "video"
    embedding = "embedding"
    binary = "binary"


class ArtifactRef(StrictModel):
    """Lightweight typed reference passed between graph nodes for media/binary/embedding artifacts."""

    artifact_ref: str
    kind: ArtifactKind
    mime_type: str = "application/octet-stream"
    relative_path: SafeRelativePath
    size_bytes: StrictInt = Field(ge=0)
    sha256: Sha256Hex
    metadata: JsonData = None


class ArtifactRecord(StrictModel):

    artifact_id: ArtifactId
    run_id: RunId
    node_id: SpecId
    iteration: StrictInt = Field(ge=1)
    kind: ArtifactKind
    schema_version: StrictInt | None = Field(default=None, ge=1)
    relative_path: SafeRelativePath
    size_bytes: StrictInt = Field(ge=0)
    sha256: Sha256Hex
    created_at: UtcDatetime
    validation: JsonData | None = Field(default=None)