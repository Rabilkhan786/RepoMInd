"""Scoped long-term memory schemas, SQLite repository, and LangMem wrapper.

Stores validated ``semantic``, ``episodic``, and ``procedural`` knowledge in
the existing ``memories`` table. Keeps workspace memories strictly isolated,
rejects secret-like strings, and never lets extraction failures discard a
completed coding task.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langmem import create_memory_manager  # type: ignore[import-untyped]
from pydantic import BaseModel, Field

from coding_agent.storage.database import ApplicationDatabase, StorageError, utc_now_iso
from coding_agent.workspace.permissions import contains_secret

MemoryScope = Literal["workspace", "global"]
MemoryType = Literal["semantic", "episodic", "procedural"]
MemoryStatus = Literal["active", "invalidated"]


class SemanticMemory(BaseModel):
    """Durable project fact (e.g. framework, layout, or architecture note)."""

    fact: str = Field(min_length=1, max_length=500)
    evidence: str | None = Field(default=None, max_length=300)


class EpisodicMemory(BaseModel):
    """Verified outcome of a previous completed coding task."""

    summary: str = Field(min_length=1, max_length=500)
    verification: str | None = Field(default=None, max_length=300)


class ProceduralMemory(BaseModel):
    """Confirmed developer convention or workflow preference."""

    preference: str = Field(min_length=1, max_length=500)


class MemoryError(StorageError):
    """Raised when memory validation or scope isolation fails."""


@dataclass(frozen=True)
class MemoryRecord:
    """Stored memory row from SQLite."""

    id: str
    scope: MemoryScope
    workspace_id: str | None
    type: MemoryType
    content: dict[str, Any]
    source_run_id: str | None
    status: MemoryStatus
    created_at: str
    updated_at: str


def _contains_secret_in_value(value: Any) -> bool:
    """Inspect raw strings recursively before JSON escaping can mask secret patterns."""
    if isinstance(value, str):
        return contains_secret(value)
    if isinstance(value, dict):
        return any(
            _contains_secret_in_value(k) or _contains_secret_in_value(v) for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set)):
        return any(_contains_secret_in_value(item) for item in value)
    return False


def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
    """Convert a SQLite row into a typed ``MemoryRecord``."""
    return MemoryRecord(
        id=row["id"],
        scope=row["scope"],
        workspace_id=row["workspace_id"],
        type=row["type"],
        content=json.loads(row["content_json"]),
        source_run_id=row["source_run_id"],
        status=row["status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class MemoryRepository:
    """Persists and retrieves workspace-isolated and approved global memories."""

    def __init__(self, db: ApplicationDatabase) -> None:
        """Bind repository to an open ``ApplicationDatabase``."""
        self.db = db

    async def save_memory(
        self,
        *,
        scope: MemoryScope,
        memory_type: MemoryType,
        content: dict[str, Any],
        workspace_id: str | None = None,
        source_run_id: str | None = None,
        memory_id: str | None = None,
    ) -> MemoryRecord:
        """Validate scope and secret hygiene, then insert or update one memory."""
        if scope == "workspace" and not workspace_id:
            raise MemoryError("Workspace-scoped memory requires workspace_id.")
        if scope == "global" and workspace_id is not None:
            raise MemoryError("Global-scoped memory must have workspace_id=None.")

        serialized = json.dumps(content, sort_keys=True, ensure_ascii=False)
        if _contains_secret_in_value(content):
            raise MemoryError("Refusing to persist secret-like content in durable memory.")

        rec_id = memory_id or str(uuid.uuid4())
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            if source_run_id is not None:
                run_cursor = await conn.execute(
                    "SELECT workspace_id FROM runs WHERE id = ?",
                    (source_run_id,),
                )
                run_row = await run_cursor.fetchone()
                if run_row is None:
                    raise MemoryError("source_run_id does not exist.")
                if scope == "workspace" and run_row["workspace_id"] != workspace_id:
                    raise MemoryError(
                        "source_run_id does not belong to the specified workspace_id."
                    )

            existing = await conn.execute(
                "SELECT id, scope, workspace_id FROM memories WHERE id = ?",
                (rec_id,),
            )
            existing_row = await existing.fetchone()
            if existing_row is not None:
                if existing_row["scope"] != scope or existing_row["workspace_id"] != workspace_id:
                    raise MemoryError(
                        f"Memory '{rec_id}' belongs to a different scope or workspace."
                    )
                await conn.execute(
                    "UPDATE memories SET type = ?, content_json = ?, source_run_id = ?, "
                    "status = 'active', updated_at = ? WHERE id = ?",
                    (memory_type, serialized, source_run_id, now, rec_id),
                )
            else:
                await conn.execute(
                    "INSERT INTO memories ("
                    "id, scope, workspace_id, type, content_json, source_run_id, status, "
                    "created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                    (rec_id, scope, workspace_id, memory_type, serialized, source_run_id, now, now),
                )
            fetch = await conn.execute("SELECT * FROM memories WHERE id = ?", (rec_id,))
            row = await fetch.fetchone()
            assert row is not None
            return _row_to_memory(row)

    async def retrieve_memories(
        self,
        *,
        workspace_id: str,
        include_global: bool = True,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        """Retrieve active memories for one workspace plus optional global preferences."""
        if include_global:
            cursor = await self.db.connection.execute(
                "SELECT * FROM memories WHERE status = 'active' AND "
                "((scope = 'workspace' AND workspace_id = ?) OR scope = 'global') "
                "ORDER BY updated_at DESC LIMIT ?",
                (workspace_id, limit),
            )
        else:
            cursor = await self.db.connection.execute(
                "SELECT * FROM memories WHERE status = 'active' AND "
                "scope = 'workspace' AND workspace_id = ? "
                "ORDER BY updated_at DESC LIMIT ?",
                (workspace_id, limit),
            )
        rows = await cursor.fetchall()
        return [_row_to_memory(row) for row in rows]

    async def invalidate_memory(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
    ) -> MemoryRecord:
        """Mark an outdated memory invalidated (optionally scoped to ``workspace_id``)."""
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            if workspace_id is None:
                cursor = await conn.execute(
                    "UPDATE memories SET status = 'invalidated', updated_at = ? WHERE id = ?",
                    (now, memory_id),
                )
            else:
                cursor = await conn.execute(
                    "UPDATE memories SET status = 'invalidated', updated_at = ? "
                    "WHERE id = ? AND scope = 'workspace' AND workspace_id = ?",
                    (now, memory_id, workspace_id),
                )
            if cursor.rowcount != 1:
                raise MemoryError(f"Memory '{memory_id}' does not exist in requested scope.")
            fetch = await conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,))
            row = await fetch.fetchone()
            assert row is not None
            return _row_to_memory(row)


async def extract_and_persist_memories(
    *,
    model: BaseChatModel,
    repo: MemoryRepository,
    workspace_id: str,
    source_run_id: str | None,
    messages: list[dict[str, str]],
) -> tuple[list[MemoryRecord], str | None]:
    """Run LangMem ``create_memory_manager`` safely without failing completed tasks.

    Returns ``(saved_records, error_message)``. Any extraction failure is
    captured and returned so the caller preserves the already-completed run.
    """
    try:
        manager = create_memory_manager(
            model,
            schemas=[SemanticMemory, EpisodicMemory, ProceduralMemory],
            enable_inserts=True,
            enable_updates=True,
            enable_deletes=False,
        )
        extracted = await manager.ainvoke({"messages": messages})
    except Exception as exc:
        return [], f"Memory extraction skipped ({type(exc).__name__}): {exc}"

    saved: list[MemoryRecord] = []
    try:
        for item in extracted:
            content = getattr(item, "content", item)
            if isinstance(content, ProceduralMemory):
                m_type: MemoryType = "procedural"
                payload = content.model_dump()
            elif isinstance(content, EpisodicMemory):
                m_type = "episodic"
                payload = content.model_dump()
            elif isinstance(content, SemanticMemory):
                m_type = "semantic"
                payload = content.model_dump()
            else:
                continue

            if _contains_secret_in_value(payload):
                continue
            record = await repo.save_memory(
                scope="workspace",
                memory_type=m_type,
                content=payload,
                workspace_id=workspace_id,
                source_run_id=source_run_id,
            )
            saved.append(record)
    except Exception as exc:
        return saved, f"Memory persistence skipped ({type(exc).__name__}): {exc}"
    return saved, None
