from collections.abc import Mapping
import math
from pathlib import Path
import re
from typing import Any

from agent_runtime.common.clock import Clock
from agent_runtime.common.redaction import redact_json_data, redact_sensitive_text
from agent_runtime.contracts.errors import ErrorCode, StructuredError
from agent_runtime.contracts.events import EventDraft, EventType
from agent_runtime.contracts.nodes import KnowledgeSearchNode
from agent_runtime.contracts.runtime import NodeKey
from agent_runtime.engine.executors.base import NodeExecutionError
from agent_runtime.engine.executors.validation import validate_against_schema
from agent_runtime.security.denylist import is_path_in_denylist
from agent_runtime.storage.database import Storage
from agent_runtime.storage.repositories import events, memory as memory_repo
from agent_runtime.validation.schema_resolver import SchemaResolver

_WORD_RE = re.compile(r"[a-zA-Z0-9_а-яА-ЯіїєґІЇЄҐ]{2,}")
_IGNORED_DIRS = frozenset({
    ".git", ".agent_memory", "node_modules", ".venv", "venv", "env",
    "__pycache__", ".pytest_cache", "dist", "build", ".next",
})


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


class KnowledgeSearchExecutor:
    """Deterministic BM25 search executor over workspace code, learned skills, and project episodes."""

    def __init__(
        self,
        node_spec: KnowledgeSearchNode,
        storage: Storage,
        clock: Clock,
        schema_resolver: SchemaResolver | None = None,
        workspace_dir: Path | None = None,
    ) -> None:
        self.node_spec = node_spec
        self.storage = storage
        self.clock = clock
        self.schema_resolver = schema_resolver
        self.workspace_dir = workspace_dir

    async def execute(self, key: NodeKey, attempt: int, input_data: Any) -> Any:
        query_str = ""
        if isinstance(input_data, str):
            query_str = input_data.strip()
        elif isinstance(input_data, Mapping):
            query_str = str(
                input_data.get("query")
                or input_data.get("task")
                or input_data.get("initial_task")
                or input_data.get("summary")
                or ""
            ).strip()

        if not query_str:
            query_str = "architecture models routes schema"

        now_start = self.clock.now()
        await self.storage.write(
            lambda tx: events.insert_event(
                tx.conn,
                EventDraft(
                    type=EventType.knowledge_started,
                    run_id=key.run_id,
                    node_id=key.node_id,
                    iteration=key.iteration,
                    attempt=attempt,
                    data=redact_json_data({"query": query_str[:300]}),
                ),
                now_start,
            )
        )

        try:
            query_tokens = set(_tokenize(query_str))
            documents: list[dict[str, Any]] = []

            # 1. Load skills and episodes from DB
            def _read_db_knowledge(conn) -> tuple[list[memory_repo.LearnedSkillRecord], list[memory_repo.ProjectEpisodeRecord]]:
                sks = memory_repo.list_skills(conn, workspace=self.workspace_dir, limit=30)
                eps = memory_repo.list_episodes(conn, workspace=self.workspace_dir, limit=10)
                return sks, eps

            skills_list, episodes_list = await self.storage.read(_read_db_knowledge)
            for sk in skills_list:
                documents.append({
                    "source": f"skill:{sk.slug}",
                    "kind": "procedural_skill",
                    "title": sk.title,
                    "text": f"{sk.title}\n{sk.content}",
                })
            for ep in episodes_list:
                documents.append({
                    "source": f"episode:{ep.run_id}",
                    "kind": "episodic_memory",
                    "title": f"{ep.outcome_status}: {ep.pipeline_id}",
                    "text": f"Status: {ep.outcome_status}\nTask: {ep.task_summary}\nOutcome: {ep.outcome_summary}\nArtifacts: {', '.join(ep.artifacts)}",
                })

            # 2. Index workspace files and symbols
            if self.workspace_dir is not None and self.workspace_dir.is_dir():
                sym_map = memory_repo.build_workspace_symbol_map(self.workspace_dir)
                if sym_map:
                    documents.append({
                        "source": "workspace_symbol_map",
                        "kind": "semantic_symbols",
                        "title": "Workspace AST Symbol & Import Graph",
                        "text": sym_map,
                    })

                ws_root = self.workspace_dir.resolve()
                for p in sorted(ws_root.rglob("*")):
                    if not p.is_file():
                        continue
                    if any(part in _IGNORED_DIRS or part.startswith(".") for part in p.parts):
                        continue
                    denied, _ = is_path_in_denylist(p)
                    if denied:
                        continue
                    if p.suffix.lower() not in (".py", ".md", ".sql", ".js", ".jsx", ".ts", ".tsx", ".html", ".json", ".yml", ".yaml", ".proto"):
                        continue
                    try:
                        if p.stat().st_size > 128 * 1024:
                            continue
                        rel_p = p.relative_to(ws_root).as_posix()
                        raw_txt = p.read_text(encoding="utf-8", errors="replace")[:4000]
                        documents.append({
                            "source": rel_p,
                            "kind": "workspace_file",
                            "title": rel_p,
                            "text": raw_txt,
                        })
                    except Exception:
                        continue

            # 3. BM25 / IDF chunk ranking
            scored_hits: list[tuple[float, dict[str, Any]]] = []
            doc_count = max(1, len(documents))
            df_counts: dict[str, int] = {qt: 0 for qt in query_tokens}
            doc_tokens_list: list[list[str]] = []

            for doc in documents:
                toks = _tokenize(f"{doc['source']} {doc['title']} {doc['text']}")
                doc_tokens_list.append(toks)
                tok_set = set(toks)
                for qt in query_tokens:
                    if qt in tok_set:
                        df_counts[qt] += 1

            for doc, toks in zip(documents, doc_tokens_list, strict=False):
                if not toks:
                    continue
                score = 0.0
                for qt in query_tokens:
                    tf = toks.count(qt)
                    if tf > 0:
                        idf = math.log(1.0 + (doc_count - df_counts[qt] + 0.5) / (df_counts[qt] + 0.5))
                        score += idf * ((tf * 2.2) / (tf + 1.2))
                if doc["kind"] == "semantic_symbols":
                    score += 0.5
                if score > 0 or len(documents) <= 5:
                    scored_hits.append((round(score, 3), doc))

            scored_hits.sort(key=lambda x: x[0], reverse=True)
            top_hits = scored_hits[:8]

            items_list = [
                f"[{doc['kind']}] {doc['source']} (score={sc}): {str(redact_sensitive_text(doc['text']))[:700]}"
                for sc, doc in top_hits
            ]
            created_files = [
                doc["source"]
                for _, doc in top_hits
                if doc["kind"] == "workspace_file"
            ]

            result: dict[str, Any] = {
                "status": "completed",
                "summary": (
                    f"Knowledge search for '{query_str[:80]}' matched {len(top_hits)} relevant memory/code items.\n\n"
                    + "\n\n---\n\n".join(items_list)
                )[:8000],
                "items": [doc["source"] for _, doc in top_hits],
                "created_files": created_files,
            }

            validate_against_schema(
                data=result,
                schema_ref=self.node_spec.output_schema,
                resolver=self.schema_resolver,
                node_id=key.node_id,
            )

            now_done = self.clock.now()
            await self.storage.write(
                lambda tx: events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.knowledge_completed,
                        run_id=key.run_id,
                        node_id=key.node_id,
                        iteration=key.iteration,
                        attempt=attempt,
                        data={"matches_count": len(top_hits), "sources": [doc["source"] for _, doc in top_hits]},
                    ),
                    now_done,
                )
            )
            return result

        except NodeExecutionError:
            raise
        except Exception as exc:
            err = StructuredError.create(
                code=ErrorCode.internal_error,
                message=f"KnowledgeSearchNode '{key.node_id}' failed: {exc}",
            )
            now_fail = self.clock.now()
            await self.storage.write(
                lambda tx: events.insert_event(
                    tx.conn,
                    EventDraft(
                        type=EventType.knowledge_failed,
                        run_id=key.run_id,
                        node_id=key.node_id,
                        iteration=key.iteration,
                        attempt=attempt,
                        error_code=err.code,
                        data={"error": err.message},
                    ),
                    now_fail,
                )
            )
            raise NodeExecutionError(err) from exc
