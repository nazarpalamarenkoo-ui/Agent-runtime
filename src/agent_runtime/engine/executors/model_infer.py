from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from agent_runtime.common.clock import Clock
from agent_runtime.common.ids import IdGenerator
from agent_runtime.common.secrets import SecretStore
from agent_runtime.contracts.artifacts import ArtifactRecord, ArtifactRef
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.nodes import ModelInferNode
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.engine.executors.n8n_nodes import render_template_value
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.models.contracts import ModelInferRequest
from agent_runtime.models.registry import DEFAULT_MODEL_REGISTRY, ModelRegistry
from agent_runtime.security.path_jail import safe_resolve_path_within_workspace
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import artifacts
from agent_runtime.validation.schema_resolver import SchemaResolver


class ModelInferNodeExecutor:
    """Executes any modality model (Diffusion, Audio, Video, Embeddings, JEV/JEPA, Ollama, ComfyUI) via ModelRegistry."""

    def __init__(
        self,
        node_spec: ModelInferNode,
        *,
        storage: Storage,
        id_generator: IdGenerator,
        clock: Clock,
        secret_store: SecretStore | None = None,
        workspace_dir: Path | None = None,
        schema_resolver: SchemaResolver | None = None,
        model_registry: ModelRegistry | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.storage = storage
        self.id_generator = id_generator
        self.clock = clock
        self.secret_store = secret_store
        self.workspace_dir = workspace_dir
        self.schema_resolver = schema_resolver
        self.model_registry = model_registry or DEFAULT_MODEL_REGISTRY

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        driver = self.model_registry.get(self.node_spec.driver)
        if driver is None:
            available = [d["name"] for d in self.model_registry.list_drivers()]
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.unsupported_feature,
                    message=f"Unknown model driver '{self.node_spec.driver}'. Available drivers: {available}",
                )
            )

        secret_val: str | None = None
        allowed_hosts: frozenset[str] = frozenset()
        if self.node_spec.credentials_ref is not None:
            if self.secret_store is None:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.internal_error,
                        message=f"ModelInferNode '{key.node_id}' requires SecretStore for '{self.node_spec.credentials_ref}'.",
                    )
                )
            entry = self.secret_store.get_secret(self.node_spec.credentials_ref)
            if entry is None:
                raise NodeExecutionError(
                    StructuredError.create(
                        code=ErrorCode.policy_denied,
                        message=f"Secret '{self.node_spec.credentials_ref}' not found.",
                    )
                )
            secret_val = entry.secret.get_secret_value()
            allowed_hosts = entry.allowed_hosts

        rendered_params = render_template_value(dict(self.node_spec.params), input_data)
        if not isinstance(rendered_params, dict):
            rendered_params = {}
        rendered_endpoint = (
            str(render_template_value(self.node_spec.endpoint, input_data))
            if self.node_spec.endpoint
            else None
        )

        req = ModelInferRequest(
            driver=self.node_spec.driver,
            model=self.node_spec.model,
            task=self.node_spec.task,
            endpoint=rendered_endpoint,
            params=rendered_params,
            input_data=input_data,
            secret_value=secret_val,
            allowed_hosts=allowed_hosts,
            workspace_dir=self.workspace_dir,
            timeout_seconds=float(self.node_spec.timeout_seconds),
        )

        try:
            infer_res = await driver.infer(req)
        except Exception as exc:
            raise NodeExecutionError(
                StructuredError.create(
                    code=ErrorCode.tool_failed,
                    message=f"ModelInferNode '{key.node_id}' ({self.node_spec.driver}/{self.node_spec.model}) failed: {exc}",
                )
            ) from exc

        artifact_refs: list[dict[str, Any]] = []
        now = self.clock.now()
        if infer_res.blobs and self.workspace_dir is not None:
            ws_root = self.workspace_dir.resolve()
            out_sub = self.node_spec.output_dir.strip().replace("\\", "/").strip("/") or "assets"
            for idx, blob in enumerate(infer_res.blobs):
                art_id = self.id_generator.artifact_id()
                base_name = blob.filename_hint.strip().replace("/", "_").replace("\\", "_") if blob.filename_hint else f"{key.node_id}_{idx}"
                if not base_name.lower().endswith(f".{blob.extension.lower()}"):
                    base_name = f"{base_name}_{str(art_id)[-6:]}.{blob.extension}"
                rel_path = f"{out_sub}/{base_name}"
                target_file = safe_resolve_path_within_workspace(rel_path, ws_root, must_exist=False)
                target_file.parent.mkdir(parents=True, exist_ok=True)
                target_file.write_bytes(blob.data)

                sha = hashlib.sha256(blob.data).hexdigest()
                rec = ArtifactRecord(
                    artifact_id=art_id,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    kind=blob.kind,
                    relative_path=rel_path,
                    size_bytes=len(blob.data),
                    sha256=sha,
                    created_at=now,
                    validation={"mime_type": blob.mime_type, **blob.metadata},
                )
                await self.storage.write(lambda tx, r=rec: artifacts.insert_artifact(tx.conn, r))
                artifact_refs.append(
                    ArtifactRef(
                        artifact_ref=str(art_id),
                        kind=blob.kind,
                        mime_type=blob.mime_type,
                        relative_path=rel_path,
                        size_bytes=len(blob.data),
                        sha256=sha,
                        metadata=blob.metadata or None,
                    ).model_dump(mode="json")
                )

        result = {
            "driver": self.node_spec.driver,
            "model": self.node_spec.model,
            "task": self.node_spec.task,
            "output": infer_res.output,
            "artifacts": artifact_refs,
        }
        validate_against_schema(result, self.node_spec.output_schema, self.schema_resolver, key.node_id)
        return result
