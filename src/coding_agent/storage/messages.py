"""Persistent user-visible message history separated from graph checkpoints."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from coding_agent.storage.database import ApplicationDatabase, StorageError, utc_now_iso

MessageRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class MessageRecord:
    """Finalized developer-visible message stored in SQLite."""

    id: str
    session_id: str
    run_id: str | None
    role: MessageRole
    content: str
    sequence: int
    created_at: str


class MessageService:
    """Appends and reads finalized conversation messages without duplicates."""

    def __init__(self, db: ApplicationDatabase) -> None:
        """Bind the service to an open ``ApplicationDatabase``."""
        self.db = db

    async def append_message(
        self,
        *,
        session_id: str,
        role: MessageRole,
        content: str,
        run_id: str | None = None,
        message_id: str | None = None,
    ) -> MessageRecord:
        """Persist one finalized message idempotently using a stable message ID."""
        msg_id = message_id or str(uuid.uuid4())
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            existing = await conn.execute(
                "SELECT id, session_id, run_id, role, content, sequence, created_at "
                "FROM messages WHERE id = ?",
                (msg_id,),
            )
            row = await existing.fetchone()
            if row is not None:
                if (
                    row["session_id"] != session_id
                    or row["run_id"] != run_id
                    or row["role"] != role
                    or row["content"] != content
                ):
                    raise StorageError(
                        f"Message ID '{msg_id}' already exists with different payload."
                    )
                return MessageRecord(
                    id=row["id"],
                    session_id=row["session_id"],
                    run_id=row["run_id"],
                    role=row["role"],
                    content=row["content"],
                    sequence=int(row["sequence"]),
                    created_at=row["created_at"],
                )

            seq_cursor = await conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM messages WHERE session_id = ?",
                (session_id,),
            )
            seq_row = await seq_cursor.fetchone()
            sequence = int(seq_row[0]) if seq_row is not None else 1
            await conn.execute(
                "INSERT INTO messages "
                "(id, session_id, run_id, role, content, sequence, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (msg_id, session_id, run_id, role, content, sequence, now),
            )
            return MessageRecord(
                id=msg_id,
                session_id=session_id,
                run_id=run_id,
                role=role,
                content=content,
                sequence=sequence,
                created_at=now,
            )

    async def list_messages(self, session_id: str) -> list[MessageRecord]:
        """Return messages for one session ordered by ascending sequence."""
        cursor = await self.db.connection.execute(
            "SELECT id, session_id, run_id, role, content, sequence, created_at "
            "FROM messages WHERE session_id = ? ORDER BY sequence ASC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        return [
            MessageRecord(
                id=row["id"],
                session_id=row["session_id"],
                run_id=row["run_id"],
                role=row["role"],
                content=row["content"],
                sequence=int(row["sequence"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]
