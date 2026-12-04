import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3

from agent_runtime.common.clock import Clock, SystemClock
from agent_runtime.contracts.base import StrictModel, UtcDatetime
from agent_runtime.daemon.paths import tokens_dir_path
from agent_runtime.storage.database import Storage
from agent_runtime.storage.writer import TransactionContext

CLIENT_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ClientRecord(StrictModel):
    client_name: str
    created_at: UtcDatetime
    revoked: bool = False
    revoked_at: UtcDatetime | None = None


def hash_token_sha256(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class ClientTokenManager:
    def __init__(
        self,
        storage: Storage,
        runtime_home: Path,
        clock: Clock | None = None,
    ) -> None:
        self.storage = storage
        self.runtime_home = runtime_home.resolve()
        self.tokens_dir = tokens_dir_path(self.runtime_home)
        self.clock = clock or SystemClock()
        self._active_hashes: dict[str, str] = {}

    def token_file_path(self, client_name: str) -> Path:
        return self.tokens_dir / f"{client_name}.token"

    async def load_cache(self) -> None:
        def _read(conn: sqlite3.Connection) -> dict[str, str]:
            cursor = conn.execute(
                "SELECT client_name, token_sha256 FROM api_clients WHERE revoked = 0;"
            )
            return {row[0]: row[1] for row in cursor.fetchall()}

        self._active_hashes = await self.storage.read(_read)

    async def ensure_default_client(self, client_name: str = "default") -> Path:
        await self.load_cache()
        token_path = self.token_file_path(client_name)
        if client_name in self._active_hashes and token_path.exists():
            return token_path

        await self.create_client(client_name, overwrite=True)
        return token_path

    async def create_client(
        self,
        client_name: str,
        *,
        overwrite: bool = False,
    ) -> tuple[ClientRecord, str]:
        if not CLIENT_NAME_RE.match(client_name):
            raise ValueError(
                f"Invalid client name '{client_name}': must be 1..64 chars of [a-zA-Z0-9_-]"
            )

        raw_token = f"art_{secrets.token_urlsafe(32)}"
        token_hash = hash_token_sha256(raw_token)
        now = self.clock.now()

        def _write(tx: TransactionContext) -> ClientRecord:
            cursor = tx.conn.execute(
                "SELECT revoked FROM api_clients WHERE client_name = ?;",
                (client_name,),
            )
            existing = cursor.fetchone()
            if existing is not None and not overwrite and existing[0] == 0:
                raise ValueError(f"Client '{client_name}' already exists and is active")

            tx.conn.execute(
                """
                INSERT INTO api_clients (client_name, token_sha256, created_at, revoked, revoked_at)
                VALUES (?, ?, ?, 0, NULL)
                ON CONFLICT(client_name) DO UPDATE SET
                    token_sha256 = excluded.token_sha256,
                    created_at = excluded.created_at,
                    revoked = 0,
                    revoked_at = NULL;
                """,
                (client_name, token_hash, now.isoformat()),
            )
            return ClientRecord(client_name=client_name, created_at=now, revoked=False)

        record = await self.storage.write(_write)

        self.tokens_dir.mkdir(parents=True, exist_ok=True)
        token_path = self.token_file_path(client_name)
        token_path.write_text(raw_token + "\n", encoding="utf-8")

        self._active_hashes[client_name] = token_hash
        return record, raw_token

    async def revoke_client(self, client_name: str) -> bool:
        self._active_hashes.pop(client_name, None)
        now = self.clock.now()

        def _write(tx: TransactionContext) -> bool:
            cursor = tx.conn.execute(
                """
                UPDATE api_clients
                SET revoked = 1, revoked_at = ?
                WHERE client_name = ? AND revoked = 0;
                """,
                (now.isoformat(), client_name),
            )
            return cursor.rowcount > 0

        updated = await self.storage.write(_write)
        token_path = self.token_file_path(client_name)
        if token_path.exists():
            try:
                token_path.unlink()
            except OSError:
                pass
        return updated

    async def list_clients(self) -> list[ClientRecord]:
        def _read(conn: sqlite3.Connection) -> list[ClientRecord]:
            cursor = conn.execute(
                """
                SELECT client_name, created_at, revoked, revoked_at
                FROM api_clients
                ORDER BY created_at ASC;
                """
            )
            return [
                ClientRecord(
                    client_name=r[0],
                    created_at=r[1],
                    revoked=bool(r[2]),
                    revoked_at=r[3],
                )
                for r in cursor.fetchall()
            ]

        return await self.storage.read(_read)

    def verify_token(self, raw_token: str) -> str | None:
        if not raw_token or not isinstance(raw_token, str):
            return None
        candidate_hash = hash_token_sha256(raw_token.strip())
        matched_client: str | None = None
        for client_name, stored_hash in list(self._active_hashes.items()):
            if hmac.compare_digest(candidate_hash, stored_hash):
                matched_client = client_name
        return matched_client