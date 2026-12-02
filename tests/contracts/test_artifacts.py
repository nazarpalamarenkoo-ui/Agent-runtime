
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agent_runtime.common.ids import ArtifactId, RunId
from agent_runtime.contracts.artifacts import ArtifactKind, ArtifactRecord
from agent_runtime.contracts.base import validate_safe_relative_path


def test_validate_safe_relative_path_success() -> None:
    """Verify safe relative paths are accepted without modification."""
    valid = [
        "artifacts/file.txt",
        "output.json",
        "nested/dir/data.bin",
        "runs/run_1/diff.patch",
    ]
    for path in valid:
        assert validate_safe_relative_path(path) == path


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "/absolute/path.txt",
        "../escape.txt",
        "nested/../../traversal.txt",
        "folder/./file.txt",
        "folder//file.txt",
        "C:/Windows/file.txt",
        "file#fragment.txt",
        "folder/ space_in_segment /file.txt",
        "file\0null.txt",
        "windows\\path\\file.txt",
    ],
)
def test_validate_safe_relative_path_rejected(unsafe_path: str) -> None:
    """Verify path safety rules reject absolute paths, directory traversal, and forbidden characters."""
    with pytest.raises(ValueError):
        validate_safe_relative_path(unsafe_path)


def test_artifact_record_valid() -> None:
    """Verify valid ArtifactRecord creation and sha256 normalization."""
    now = datetime.now(UTC)
    sha_value = "b" * 64
    record = ArtifactRecord(
        artifact_id=ArtifactId("art_1"),
        run_id=RunId("run_1"),
        node_id="agent_1",
        iteration=1,
        kind=ArtifactKind.patch,
        schema_version=1,
        relative_path="runs/run_1/changes.patch",
        size_bytes=1024,
        sha256=sha_value.upper(),  # Should be normalized to lowercase
        created_at=now,
        validation={"passed": True},
    )
    assert record.sha256 == sha_value.lower()
    assert record.relative_path == "runs/run_1/changes.patch"
    assert record.size_bytes == 1024


@pytest.mark.parametrize(
    "bad_sha",
    [
        "a" * 63,
        "a" * 65,
        "z" * 64,  # Not valid hexadecimal
        "not_a_hash",
    ],
)
def test_artifact_record_invalid_sha(bad_sha: str) -> None:
    """Ensure sha256 must be exactly 64 hexadecimal characters."""
    now = datetime.now(UTC)
    with pytest.raises(ValidationError):
        ArtifactRecord(
            artifact_id=ArtifactId("art_1"),
            run_id=RunId("run_1"),
            node_id="node_1",
            iteration=1,
            kind=ArtifactKind.file,
            relative_path="valid/path.txt",
            size_bytes=50,
            sha256=bad_sha,
            created_at=now,
        )


def test_artifact_record_rejects_unsafe_path() -> None:
    """Ensure ArtifactRecord validates relative_path against path traversal."""
    now = datetime.now(UTC)
    with pytest.raises(ValidationError) as exc:
        ArtifactRecord(
            artifact_id=ArtifactId("art_1"),
            run_id=RunId("run_1"),
            node_id="node_1",
            iteration=1,
            kind=ArtifactKind.file,
            relative_path="../outside.txt",
            size_bytes=50,
            sha256="c" * 64,
            created_at=now,
        )
    assert "parent directory traversal" in str(exc.value)