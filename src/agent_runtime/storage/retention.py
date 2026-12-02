from datetime import datetime

from agent_runtime.storage.database import Storage
from agent_runtime.storage.writer import TransactionContext, WriterThread


async def purge_expired_payloads(
    storage: Storage | WriterThread,
    now: datetime | None = None,
    batch_size: int = 500,
) -> int:
    total_purged = 0

    while True:
        def _job(tx: TransactionContext) -> list[str]:
            ts = now or tx.now
            now_iso = ts.isoformat()
            cursor = tx.conn.execute(
                """
                SELECT payload_id
                FROM payloads
                WHERE expires_at IS NOT NULL
                  AND expires_at <= ?
                  AND run_id NOT IN (SELECT run_id FROM runs WHERE pinned = 1)
                LIMIT ?;
                """,
                (now_iso, batch_size),
            )
            ids = [row[0] for row in cursor.fetchall()]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                tx.conn.execute(
                    f"DELETE FROM payloads WHERE payload_id IN ({placeholders});",
                    ids,
                )
            return ids

        deleted_ids = await storage.write(_job)
        total_purged += len(deleted_ids)

        if len(deleted_ids) < batch_size:
            break

    return total_purged