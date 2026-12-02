import json
from pathlib import Path

import pytest

from agent_runtime.validation.schema_export import (
    export_pipeline_schema,
    main,
    render_pipeline_schema,
    write_pipeline_schema,
)


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path(__file__).resolve().parents[2]


COMMITTED_SCHEMA = _find_repo_root() / "docs" / "schemas" / "pipeline.v1.schema.json"


def test_committed_schema_is_up_to_date() -> None:
    assert COMMITTED_SCHEMA.read_text(encoding="utf-8") == render_pipeline_schema(), (
        "The pipeline contract changed. Regenerate the file with: "
        "python -m agent_runtime.validation.schema_export docs/schemas/pipeline.v1.schema.json"
    )


def test_aliases_are_used_in_the_export() -> None:
    text = json.dumps(export_pipeline_schema())

    assert '"from"' in text
    assert '"$ref"' in text
    assert '"from_"' not in text


def test_render_is_stable_and_ends_with_newline() -> None:
    assert render_pipeline_schema() == render_pipeline_schema()
    assert render_pipeline_schema().endswith("}\n")


def test_write_creates_parent_directories(tmp_path: Path) -> None:
    target = write_pipeline_schema(tmp_path / "deep" / "dir" / "schema.json")

    assert target.read_text(encoding="utf-8") == render_pipeline_schema()


def test_cli_requires_an_explicit_output_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code == 2

    assert main([str(tmp_path / "out.json")]) == 0
    assert (tmp_path / "out.json").exists()
    assert "written:" in capsys.readouterr().out