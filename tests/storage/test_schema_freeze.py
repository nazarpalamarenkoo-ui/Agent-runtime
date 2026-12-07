from pathlib import Path
import sqlite3
import pytest

from agent_runtime.common.clock import SystemClock
from agent_runtime.storage.database import open_storage
from agent_runtime.storage.migrations import get_migration_sql, split_sql_statements

EXPECTED_V1_TABLES = frozenset({
    "spec_snapshots",
    "runs",
    "node_executions",
    "events",
    "payloads",
    "artifacts",
    "tool_calls",
    "edge_traversals",
    "mcp_processes",
    "api_clients",
})

EXPECTED_V1_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "spec_snapshots": ("spec_hash", "spec_json", "schemas_json", "created_at"),
    "runs": (
        "run_id",
        "pipeline_id",
        "spec_hash",
        "status",
        "input",
        "workspace",
        "pinned",
        "created_at",
        "started_at",
        "finished_at",
        "error",
    ),
    "node_executions": (
        "run_id",
        "node_id",
        "iteration",
        "status",
        "attempt",
        "started_at",
        "finished_at",
        "retry_at",
        "output",
        "output_artifact",
        "error",
    ),
    "events": (
        "seq",
        "run_id",
        "ts",
        "type",
        "node_id",
        "iteration",
        "attempt",
        "error_code",
        "data",
        "payload_id",
    ),
    "payloads": ("payload_id", "run_id", "kind", "content", "created_at", "expires_at"),
    "artifacts": (
        "artifact_id",
        "run_id",
        "node_id",
        "iteration",
        "kind",
        "schema_version",
        "relative_path",
        "size_bytes",
        "sha256",
        "created_at",
        "validation",
    ),
    "tool_calls": (
        "call_id",
        "run_id",
        "node_id",
        "iteration",
        "attempt",
        "tool",
        "operation",
        "effect",
        "status",
        "intent_at",
        "finished_at",
        "args_payload_id",
        "result_payload_id",
        "error",
    ),
    "edge_traversals": ("run_id", "edge_index", "count"),
    "mcp_processes": ("pid", "create_time", "slug", "run_id", "started_at"),
    "api_clients": ("client_name", "token_sha256", "created_at", "revoked", "revoked_at"),
}


@pytest.mark.asyncio
async def test_fresh_db_contains_all_tables_and_matches_frozen_0001_schema(tmp_path: Path):
    db_dir = tmp_path / "fresh_db"
    async with open_storage(db_dir, SystemClock()) as storage:
        def _inspect(conn: sqlite3.Connection):
            user_ver = conn.execute("PRAGMA user_version;").fetchone()[0]
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
            tables = {r[0] for r in rows}

            cols_by_table: dict[str, tuple[str, ...]] = {}
            for tbl in sorted(tables):
                info_rows = conn.execute(f"PRAGMA table_info({tbl});").fetchall()
                cols_by_table[tbl] = tuple(r[1] for r in info_rows)

            triggers = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger';").fetchall()
            }
            return user_ver, tables, cols_by_table, triggers

        user_ver, tables, cols_by_table, triggers = await storage.read(_inspect)

        assert user_ver == 7
        assert EXPECTED_V1_TABLES.issubset(tables)
        for tbl_name, expected_cols in EXPECTED_V1_TABLE_COLUMNS.items():
            assert cols_by_table[tbl_name] == expected_cols
        assert "trg_events_prevent_update" in triggers
        assert "trg_events_prevent_delete" in triggers

        # Verify 0001_initial.sql contains no statements outside frozen DDL
        sql_0001 = get_migration_sql("0001_initial.sql")
        stmts = split_sql_statements(sql_0001)
        assert len(stmts) == 16, (
            "0001_initial.sql is FROZEN after Phase 4 acceptance! "
            "New schema changes must be added in 0002_*.sql migration."
        )
