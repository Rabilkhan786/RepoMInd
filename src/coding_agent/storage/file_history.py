"""SQLite file-history snapshots, conflict-safe rollback, and crash reconciliation.

Stores exact original file bytes and SHA-256 hashes in the ``file_history``
table before any permitted mutation touches the filesystem.
"""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Literal

from coding_agent.storage.database import ApplicationDatabase, StorageError, utc_now_iso

FileAction = Literal["create", "edit", "delete", "restore"]
FileHistoryStatus = Literal["pending", "applied", "failed", "uncertain", "restored"]


class FileHistoryError(StorageError):
    """Raised when a file-history snapshot, conflict check, or restore fails."""


@dataclass(frozen=True)
class FileHistoryRecord:
    """Recorded before/after fingerprint for one affected workspace file."""

    id: str
    tool_execution_id: str
    relative_path: str
    action: FileAction
    before_exists: bool
    before_content: bytes | None
    before_hash: str | None
    expected_after_exists: bool
    expected_after_hash: str | None
    after_hash: str | None
    status: FileHistoryStatus
    reverses_id: str | None
    created_at: str
    completed_at: str | None


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of exact file bytes."""
    return hashlib.sha256(data).hexdigest()


def _row_to_record(row: sqlite3.Row) -> FileHistoryRecord:
    """Convert a SQLite row into a typed ``FileHistoryRecord``."""
    return FileHistoryRecord(
        id=row["id"],
        tool_execution_id=row["tool_execution_id"],
        relative_path=row["relative_path"],
        action=row["action"],
        before_exists=bool(row["before_exists"]),
        before_content=bytes(row["before_content"]) if row["before_content"] is not None else None,
        before_hash=row["before_hash"],
        expected_after_exists=bool(row["expected_after_exists"]),
        expected_after_hash=row["expected_after_hash"],
        after_hash=row["after_hash"],
        status=row["status"],
        reverses_id=row["reverses_id"],
        created_at=row["created_at"],
        completed_at=row["completed_at"],
    )


class FileHistoryService:
    """Persists pre-mutation snapshots and supports conflict-safe restoration."""

    def __init__(self, db: ApplicationDatabase) -> None:
        """Bind service to an open ``ApplicationDatabase``."""
        self.db = db

    async def record_pending(
        self,
        *,
        tool_execution_id: str,
        relative_path: str,
        action: FileAction,
        before_bytes: bytes | None,
        expected_after_bytes: bytes | None,
        reverses_id: str | None = None,
    ) -> FileHistoryRecord:
        """Persist a pending file-history snapshot BEFORE mutating disk."""
        before_exists = 1 if before_bytes is not None else 0
        before_hash = sha256_bytes(before_bytes) if before_bytes is not None else None
        expected_exists = 1 if expected_after_bytes is not None else 0
        expected_hash = (
            sha256_bytes(expected_after_bytes) if expected_after_bytes is not None else None
        )
        record_id = str(uuid.uuid4())
        now = utc_now_iso()

        async with self.db.transaction() as conn:
            await conn.execute(
                "INSERT INTO file_history ("
                "id, tool_execution_id, relative_path, action, "
                "before_exists, before_content, before_hash, "
                "expected_after_exists, expected_after_hash, after_hash, "
                "status, reverses_id, created_at, completed_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'pending', ?, ?, NULL)",
                (
                    record_id,
                    tool_execution_id,
                    relative_path,
                    action,
                    before_exists,
                    before_bytes,
                    before_hash,
                    expected_exists,
                    expected_hash,
                    reverses_id,
                    now,
                ),
            )
            cursor = await conn.execute("SELECT * FROM file_history WHERE id = ?", (record_id,))
            row = await cursor.fetchone()
            assert row is not None
            return _row_to_record(row)

    async def get_record(self, record_id: str) -> FileHistoryRecord | None:
        """Fetch one file-history record by ID."""
        cursor = await self.db.connection.execute(
            "SELECT * FROM file_history WHERE id = ?",
            (record_id,),
        )
        row = await cursor.fetchone()
        return _row_to_record(row) if row is not None else None

    async def mark_applied(
        self,
        *,
        record_id: str,
        after_hash: str | None,
    ) -> FileHistoryRecord:
        """Confirm a pending mutation succeeded with observed ``after_hash``."""
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            cursor = await conn.execute("SELECT * FROM file_history WHERE id = ?", (record_id,))
            row = await cursor.fetchone()
            if row is None:
                raise FileHistoryError(f"File history record '{record_id}' does not exist.")
            if row["status"] != "pending":
                raise FileHistoryError(
                    f"Cannot mark file history record '{record_id}' applied from status "
                    f"'{row['status']}'."
                )
            expected = row["expected_after_hash"]
            if after_hash != expected:
                raise FileHistoryError(
                    f"Observed hash '{after_hash}' does not match expected '{expected}'."
                )
            await conn.execute(
                "UPDATE file_history SET status = 'applied', after_hash = ?, completed_at = ? "
                "WHERE id = ?",
                (after_hash, now, record_id),
            )
            # If this was a restore action, atomically mark the original record restored.
            if row["action"] == "restore" and row["reverses_id"] is not None:
                await conn.execute(
                    "UPDATE file_history SET status = 'restored' WHERE id = ? "
                    "AND status = 'applied'",
                    (row["reverses_id"],),
                )
            updated = await conn.execute("SELECT * FROM file_history WHERE id = ?", (record_id,))
            out = await updated.fetchone()
            assert out is not None
            return _row_to_record(out)

    async def mark_status(
        self,
        *,
        record_id: str,
        status: Literal["failed", "uncertain"],
    ) -> FileHistoryRecord:
        """Record a failed or uncertain outcome on a pending file-history row."""
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            cursor = await conn.execute(
                "UPDATE file_history SET status = ?, completed_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (status, now, record_id),
            )
            if cursor.rowcount != 1:
                raise FileHistoryError(
                    f"File history record '{record_id}' does not exist or is not pending."
                )
            fetch = await conn.execute("SELECT * FROM file_history WHERE id = ?", (record_id,))
            row = await fetch.fetchone()
            assert row is not None
            return _row_to_record(row)

    async def reconcile_pending(
        self,
        *,
        record_id: str,
        current_bytes: bytes | None,
    ) -> FileHistoryRecord:
        """Reconcile an interrupted pending record against actual bytes on disk.

        - Matches ``expected_after_hash`` -> mark ``applied``.
        - Matches ``before_hash`` -> mark ``failed`` (disk unchanged).
        - Matches neither -> mark ``uncertain`` (requires developer review).
        """
        current_hash = sha256_bytes(current_bytes) if current_bytes is not None else None
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            cursor = await conn.execute("SELECT * FROM file_history WHERE id = ?", (record_id,))
            row = await cursor.fetchone()
            if row is None:
                raise FileHistoryError(f"File history record '{record_id}' does not exist.")
            if row["status"] != "pending":
                return _row_to_record(row)
            if current_hash == row["expected_after_hash"]:
                await conn.execute(
                    "UPDATE file_history SET status = 'applied', after_hash = ?, completed_at = ? "
                    "WHERE id = ?",
                    (current_hash, now, record_id),
                )
                if row["action"] == "restore" and row["reverses_id"] is not None:
                    await conn.execute(
                        "UPDATE file_history SET status = 'restored' WHERE id = ? "
                        "AND status = 'applied'",
                        (row["reverses_id"],),
                    )
            elif current_hash == row["before_hash"]:
                await conn.execute(
                    "UPDATE file_history SET status = 'failed', completed_at = ? WHERE id = ?",
                    (now, record_id),
                )
            else:
                await conn.execute(
                    "UPDATE file_history SET status = 'uncertain', completed_at = ? WHERE id = ?",
                    (now, record_id),
                )
            fetch = await conn.execute("SELECT * FROM file_history WHERE id = ?", (record_id,))
            out = await fetch.fetchone()
            assert out is not None
            return _row_to_record(out)
