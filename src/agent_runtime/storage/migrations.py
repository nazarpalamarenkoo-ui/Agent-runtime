import importlib.resources
import sqlite3
from pathlib import Path

from agent_runtime.storage.errors import DatabaseTooNew


def get_migration_sql(name: str = "0001_initial.sql") -> str:
    package = importlib.resources.files("agent_runtime.storage.sql")
    return (package / name).read_text(encoding="utf-8")


def split_sql_statements(sql: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []

    for line in sql.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        current.append(line)
        chunk = "".join(current)
        if sqlite3.complete_statement(chunk):
            statements.append(chunk.strip())
            current = []

    if current:
        remaining = "".join(current).strip()
        if remaining:
            statements.append(remaining)

    return statements


def backup_database(src_conn: sqlite3.Connection, backup_path: Path) -> None:
    """Safely backs up a database in WAL mode using the SQLite Online Backup API."""
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    dst_conn = sqlite3.connect(str(backup_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()


def migrate(
    conn: sqlite3.Connection,
    backup_dir: Path | None = None,
) -> None:
    cursor = conn.execute("PRAGMA user_version;")
    current_version: int = cursor.fetchone()[0]

    migrations = [
        (1, "0001_initial.sql"),
        (2, "0002_memory_and_skills.sql"),
        (3, "0003_media_artifacts.sql"),
        (4, "0004_harness_checkpoints.sql"),
        (5, "0005_projects_and_chats.sql"),
        (6, "0006_profile_scoped_skills.sql"),
        (7, "0007_episode_outcomes.sql"),
    ]
    max_version = migrations[-1][0]

    if current_version > max_version:
        raise DatabaseTooNew(
            f"Database schema version {current_version} is newer than maximum supported version {max_version}"
        )

    if 0 < current_version < max_version and backup_dir is not None:
        backup_file = backup_dir / f"db_backup_v{current_version}.sqlite"
        backup_database(conn, backup_file)

    for version, filename in migrations:
        if version > current_version:
            sql_text = get_migration_sql(filename)
            statements = split_sql_statements(sql_text)

            in_tx = conn.in_transaction
            if not in_tx:
                conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in statements:
                    conn.execute(stmt)
                conn.execute(f"PRAGMA user_version = {version};")
                if not in_tx:
                    conn.execute("COMMIT;")
            except BaseException:
                if not in_tx:
                    conn.execute("ROLLBACK;")
                raise
