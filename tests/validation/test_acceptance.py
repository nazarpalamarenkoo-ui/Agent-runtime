import shutil
from pathlib import Path
from typing import Any

import pytest

from agent_runtime.validation.issues import IssueCode
from agent_runtime.validation.loader import load_pipeline_data, load_pipeline_file
from agent_runtime.validation.schema_resolver import FileSchemaResolver


@pytest.fixture
def example_dir(tmp_path: Path, fixtures_dir: Path) -> Path:
    """Lay the fixtures out the way `$ref` expects: <dir>/pipeline.json + <dir>/schemas/*.json."""
    (tmp_path / "schemas").mkdir()
    shutil.copy(fixtures_dir / "pipeline_example.json", tmp_path / "pipeline.json")
    shutil.copy(fixtures_dir / "review_result.v1.json", tmp_path / "schemas" / "review_result.v1.json")
    return tmp_path


def test_example_file_gives_an_empty_report(example_dir: Path) -> None:
    result = load_pipeline_file(example_dir / "pipeline.json")

    assert result.spec is not None
    assert result.report.issues == ()
    assert result.ok


def test_example_data_with_explicit_file_resolver(example_dir: Path, example_pipeline_data: dict[str, Any]) -> None:
    result = load_pipeline_data(example_pipeline_data, resolver=FileSchemaResolver(example_dir))

    assert result.report.issues == ()


def test_schema_checks_are_on_by_default_for_files(example_dir: Path) -> None:
    (example_dir / "schemas" / "review_result.v1.json").unlink()

    result = load_pipeline_file(example_dir / "pipeline.json")

    assert [i.code for i in result.report.issues] == [IssueCode.schema_file_not_found]
    assert not result.ok


def test_explicit_schema_dir_overrides_the_default(example_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere")  # no schemas here

    result = load_pipeline_file(example_dir / "pipeline.json", schema_dir=elsewhere)

    assert [i.code for i in result.report.issues] == [IssueCode.schema_file_not_found]


def test_resolver_and_schema_dir_are_mutually_exclusive(example_dir: Path) -> None:
    with pytest.raises(ValueError, match="not both"):
        load_pipeline_file(
            example_dir / "pipeline.json",
            resolver=FileSchemaResolver(example_dir),
            schema_dir=example_dir,
        )
