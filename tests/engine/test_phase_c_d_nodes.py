import base64
import json
from pathlib import Path
from typing import Any

import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.contracts.artifacts import ArtifactKind
from agent_runtime.contracts.states import RunStatus
from agent_runtime.engine.engine import Engine
from agent_runtime.models.contracts import GeneratedMediaBlob, ModelInferRequest, ModelInferResult, ModelModality
from agent_runtime.models.registry import DEFAULT_MODEL_REGISTRY
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.repositories import artifacts
from agent_runtime.validation.loader import load_pipeline_data


@pytest.mark.asyncio
async def test_phase_c_code_and_foreach_pipeline_end_to_end(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    raw_spec: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": {"id": "n8n_code_foreach", "name": "Code + ForEach Test", "version": 1},
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "prep",
                "type": "code",
                "language": "python",
                "script": "result = {'items': [x * 2 for x in input_data['nums']]}",
            },
            {
                "id": "loop",
                "type": "for_each",
                "items_field": "items",
                "mode": "code",
                "language": "python",
                "script": "result = {'index': input_data['index'], 'val': input_data['item'] + 1}",
                "max_concurrency": 3,
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "prep"},
            {"from": "prep", "to": "loop"},
            {"from": "loop", "to": "out"},
        ],
    }

    loaded = load_pipeline_data(raw_spec, resolver=None)
    assert loaded.ok and loaded.spec is not None, [e.message for e in loaded.report.errors]

    async with open_storage(tmp_path / "db", SystemClock()) as storage:
        engine = Engine(storage, storage_home=tmp_path / "db")
        try:
            run = await engine.start_run(loaded.spec, {"nums": [1, 2, 3]}, workspace=ws, wait=True)
            assert run.status == RunStatus.succeeded
            out = await engine.get_run_output(run.run_id)
            assert out == {
                "count": 3,
                "results": [
                    {"index": 0, "val": 3},
                    {"index": 1, "val": 5},
                    {"index": 2, "val": 7},
                ],
            }
        finally:
            await engine.shutdown()


@pytest.mark.asyncio
async def test_phase_c_human_gate_pauses_and_resumes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    raw_spec: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": {"id": "n8n_human_gate", "name": "Human Gate Test", "version": 1},
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "review_gate",
                "type": "human_gate",
                "prompt": "Approve deploying {{ input.env }}?",
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "review_gate"},
            {"from": "review_gate", "to": "out"},
        ],
    }

    loaded = load_pipeline_data(raw_spec, resolver=None)
    assert loaded.ok and loaded.spec is not None

    async with open_storage(tmp_path / "db", SystemClock()) as storage:
        engine = Engine(storage, storage_home=tmp_path / "db")
        try:
            run = await engine.start_run(loaded.spec, {"env": "staging"}, workspace=ws, wait=True)
            assert run.status == RunStatus.waiting_for_approval

            detail = await engine.approve_run(run.run_id, feedback="Looks good, ship it!", wait=True)
            assert detail.run.status == RunStatus.succeeded
            out = await engine.get_run_output(run.run_id)
            assert isinstance(out, dict)
            assert out["approved"] is True
            assert out["feedback"] == "Looks good, ship it!"
        finally:
            await engine.shutdown()


@pytest.mark.asyncio
async def test_phase_d_model_infer_python_local_and_media_artifact(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    # Fake 1x1 PNG bytes returned by a local Python model script (simulating Diffusion / JEV / PyTorch)
    fake_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    model_script = ws / "local_diffusion_mock.py"
    model_script.write_text(
        "import base64, json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        f"b64 = {base64.b64encode(fake_png).decode('ascii')!r}\n"
        "print(json.dumps({'model': req['model'], 'prompt_echo': req['params'].get('prompt'), 'image_base64': b64}))\n",
        encoding="utf-8",
    )

    raw_spec: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": {"id": "phase_d_diffusion", "name": "Local Diffusion Model Test", "version": 1},
        "nodes": [
            {"id": "inp", "type": "input"},
            {
                "id": "gen_img",
                "type": "model_infer",
                "driver": "python_local",
                "model": "flux-local-test",
                "task": "image_generate",
                "endpoint": str(model_script),
                "params": {"prompt": "Banner for {{ input.brand }}"},
                "output_dir": "assets",
            },
            {"id": "out", "type": "output"},
        ],
        "edges": [
            {"from": "inp", "to": "gen_img"},
            {"from": "gen_img", "to": "out"},
        ],
    }

    loaded = load_pipeline_data(raw_spec, resolver=None)
    assert loaded.ok and loaded.spec is not None

    async with open_storage(tmp_path / "db", SystemClock()) as storage:
        engine = Engine(storage, storage_home=tmp_path / "db")
        try:
            run = await engine.start_run(loaded.spec, {"brand": "NovaShop"}, workspace=ws, wait=True)
            assert run.status == RunStatus.succeeded

            out = await engine.get_run_output(run.run_id)
            assert isinstance(out, dict)
            assert out["output"]["prompt_echo"] == "Banner for NovaShop"
            assert len(out["artifacts"]) == 1
            art_ref = out["artifacts"][0]
            assert art_ref["kind"] == "image"
            assert art_ref["mime_type"] == "image/png"
            saved_png = ws / art_ref["relative_path"]
            assert saved_png.is_file()
            assert saved_png.read_bytes() == fake_png

            # Verify SQLite artifacts table persisted kind='image' cleanly via 0003 migration
            db_kinds = await storage.read(
                lambda conn: [r[0] for r in conn.execute("SELECT kind FROM artifacts WHERE run_id = ?;", (str(run.run_id),)).fetchall()]
            )
            assert db_kinds == [ArtifactKind.image.value]
        finally:
            await engine.shutdown()


def test_phase_d_custom_driver_registration() -> None:
    class DummyJevDriver:
        name = "jev_custom_test"
        supported_modalities = frozenset({ModelModality.embedding, ModelModality.json})

        async def infer(self, req: ModelInferRequest) -> ModelInferResult:
            return ModelInferResult(output={"embedding": [0.1, 0.2, 0.3]})

    DEFAULT_MODEL_REGISTRY.register(DummyJevDriver())
    assert DEFAULT_MODEL_REGISTRY.get("jev_custom_test") is not None
    names = [d["name"] for d in DEFAULT_MODEL_REGISTRY.list_drivers()]
    assert "diffusers_http" in names
    assert "comfyui" in names
    assert "ollama" in names
    assert "python_local" in names
    assert "jev_custom_test" in names
