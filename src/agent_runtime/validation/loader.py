from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from agent_runtime.contracts.pipeline import PipelineSpec
from agent_runtime.validation.issues import Issue, IssueCode, ValidationReport, error
from agent_runtime.validation.json_io import (
    FileReadError,
    FileTooLarge,
    InvalidEncoding,
    loads_strict,
    read_text_limited,
)
from agent_runtime.validation.pipeline_validator import validate_pipeline
from agent_runtime.validation.schema_resolver import FileSchemaResolver, SchemaResolver

MAX_PIPELINE_FILE_BYTES: Final[int] = 2 * 1024 * 1024
SUPPORTED_SCHEMA_VERSION: Final[int] = 1


@dataclass(frozen=True)
class LoadResult:
    spec: PipelineSpec | None
    report: ValidationReport

    @property
    def ok(self) -> bool:
        return self.spec is not None and self.report.ok


def _fail(issue: Issue) -> LoadResult:
    return LoadResult(spec=None, report=ValidationReport.from_issues([issue]))


def load_pipeline_file(
    path: Path | str,
    *,
    resolver: SchemaResolver | None = None,
    schema_dir: Path | str | None = None,
    max_bytes: int = MAX_PIPELINE_FILE_BYTES,
) -> LoadResult:
    if resolver is not None and schema_dir is not None:
        raise ValueError("pass either 'resolver' or 'schema_dir', not both")

    file_path = Path(path)
    try:
        text = read_text_limited(file_path, max_bytes)
    except FileTooLarge as err:
        return _fail(error(IssueCode.file_too_large, (), f"Pipeline {err}"))
    except InvalidEncoding as err:
        return _fail(error(IssueCode.invalid_encoding, (), f"Pipeline {err}"))
    except FileReadError as err:
        return _fail(error(IssueCode.file_unreadable, (), f"Cannot read pipeline file: {err}"))

    if resolver is None:
        resolver = FileSchemaResolver(schema_dir if schema_dir is not None else file_path.parent)
    return load_pipeline_text(text, resolver=resolver)


def load_pipeline_text(text: str, *, resolver: SchemaResolver | None) -> LoadResult:
    try:
        data, duplicates = loads_strict(text.removeprefix("\ufeff"))
    except RecursionError:
        return _fail(error(IssueCode.invalid_json, (), "JSON is nested too deeply"))
    except ValueError as err:
        return _fail(error(IssueCode.invalid_json, (), f"Invalid JSON: {err}"))
    if duplicates:
        return LoadResult(
            spec=None,
            report=ValidationReport.from_issues(
                error(
                    IssueCode.duplicate_json_key,
                    (),
                    f"Duplicate key '{key}' within one object: the earlier value would be silently lost",
                )
                for key in duplicates
            ),
        )
    return load_pipeline_data(data, resolver=resolver)


def load_pipeline_data(data: Any, *, resolver: SchemaResolver | None) -> LoadResult:
    if not isinstance(data, Mapping):
        return _fail(error(IssueCode.root_not_object, (), "The document root must be a JSON object"))

    if (version_issue := _check_schema_version(data)) is not None:
        return _fail(version_issue)

    try:
        spec = PipelineSpec.model_validate(data)
    except ValidationError as err:
        return LoadResult(
            spec=None,
            report=ValidationReport.from_issues(
                error(IssueCode.schema_error, tuple(e["loc"]), f"{e['msg']} ({e['type']})")
                for e in err.errors(include_input=False, include_url=False, include_context=False)
            ),
        )

    return LoadResult(spec=spec, report=validate_pipeline(spec, resolver))


def _check_schema_version(data: Mapping[str, Any]) -> Issue | None:
    path = ("schema_version",)
    if "schema_version" not in data:
        return error(IssueCode.schema_version_missing, path, "Missing field 'schema_version'")
    version = data["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        return error(IssueCode.schema_version_invalid, path, "'schema_version' must be an integer")
    if version > SUPPORTED_SCHEMA_VERSION:
        return error(
            IssueCode.schema_version_too_new,
            path,
            f"File is newer (schema_version {version}) than this build supports ({SUPPORTED_SCHEMA_VERSION})",
        )
    if version < SUPPORTED_SCHEMA_VERSION:
        return error(
            IssueCode.schema_version_too_old,
            path,
            f"schema_version {version} is outdated and there are no migrations in v1 "
            f"(supported: {SUPPORTED_SCHEMA_VERSION})",
        )
    return None