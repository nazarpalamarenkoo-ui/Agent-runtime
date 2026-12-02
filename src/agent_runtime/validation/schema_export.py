import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_runtime.contracts.pipeline import PipelineSpec


def export_pipeline_schema() -> dict[str, Any]:
    """JSON Schema of the input document, with aliases (from, $ref)."""
    return PipelineSpec.model_json_schema(by_alias=True, mode="validation")


def render_pipeline_schema() -> str:
    """Stable text form: sorted keys, 2-space indent, trailing newline."""
    return json.dumps(export_pipeline_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_pipeline_schema(path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_pipeline_schema(), encoding="utf-8", newline="\n")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the PipelineSpec JSON Schema.")
    parser.add_argument("output", type=Path, help="path of the schema file to write")
    args = parser.parse_args(argv)
    print(f"written: {write_pipeline_schema(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
