"""Async SQLite connection manager and versioned application schema migrations.

Maintains the eight application-owned tables in ``application.sqlite3`` under
the configured local data directory, strictly separate from LangGraph's
``checkpoints.sqlite3``.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import aiosqlite

SCHEMA_VERSION = 1
DEFAULT_BUSY_TIMEOUT_MS = 5_000

MIGRATION_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS workspaces (
        id TEXT PRIMARY KEY,
        root_path TEXT NOT NULL UNIQUE,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        title TEXT NOT NULL,
        model TEXT NOT NULL,
        mode TEXT NOT NULL CHECK (mode IN ('ask', 'plan', 'build')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE RESTRICT,
        UNIQUE (id, workspace_id)
    )
    """,
    (
        "CREATE INDEX IF NOT EXISTS ix_sessions_workspace_updated "
        "ON sessions(workspace_id, updated_at)"
    ),
    """
    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        model TEXT NOT NULL,
        mode TEXT NOT NULL CHECK (mode IN ('ask', 'plan', 'build')),
        config_hash TEXT NOT NULL,
        owner_token TEXT,
        owner_process_identity TEXT,
        status TEXT NOT NULL CHECK (
            status IN (
                'running',
                'waiting_approval',
                'waiting_input',
                'succeeded',
                'failed',
                'cancelled',
                'uncertain'
            )
        ),
        error TEXT,
        started_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        finished_at TEXT,
        FOREIGN KEY (session_id, workspace_id)
            REFERENCES sessions(id, workspace_id) ON DELETE RESTRICT,
        UNIQUE (id, session_id),
        CHECK (
            (owner_token IS NULL AND owner_process_identity IS NULL)
            OR (owner_token IS NOT NULL AND owner_process_identity IS NOT NULL)
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_runs_session_started ON runs(session_id, started_at)",
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_runs_active_workspace
    ON runs(workspace_id)
    WHERE status IN ('running', 'waiting_approval', 'waiting_input', 'uncertain')
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        sequence INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE RESTRICT,
        FOREIGN KEY (run_id, session_id) REFERENCES runs(id, session_id) ON DELETE RESTRICT,
        UNIQUE (session_id, sequence)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_executions (
        id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        tool_call_id TEXT NOT NULL,
        parent_tool_execution_id TEXT,
        tool_name TEXT NOT NULL,
        arguments_json TEXT NOT NULL,
        arguments_hash TEXT NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN (
                'proposed',
                'waiting_approval',
                'waiting_input',
                'running',
                'succeeded',
                'failed',
                'denied',
                'cancelled',
                'uncertain'
            )
        ),
        result_json TEXT,
        error TEXT,
        exit_code INTEGER,
        created_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE RESTRICT,
        FOREIGN KEY (parent_tool_execution_id, run_id)
            REFERENCES tool_executions(id, run_id) ON DELETE RESTRICT,
        UNIQUE (id, run_id),
        CHECK (parent_tool_execution_id IS NULL OR parent_tool_execution_id != id)
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_tools_root_call
    ON tool_executions(run_id, tool_call_id)
    WHERE parent_tool_execution_id IS NULL
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_tools_child_call
    ON tool_executions(run_id, parent_tool_execution_id, tool_call_id)
    WHERE parent_tool_execution_id IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS permission_decisions (
        id TEXT PRIMARY KEY,
        tool_execution_id TEXT NOT NULL,
        arguments_hash TEXT NOT NULL,
        decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny', 'approve', 'reject')),
        decision_source TEXT NOT NULL CHECK (decision_source IN ('policy', 'developer')),
        reason TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (tool_execution_id) REFERENCES tool_executions(id) ON DELETE RESTRICT,
        CHECK (
            (decision_source = 'policy' AND decision IN ('allow', 'deny'))
            OR (decision_source = 'developer' AND decision IN ('approve', 'reject'))
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_permission_decisions_tool_created
    ON permission_decisions(tool_execution_id, created_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS file_history (
        id TEXT PRIMARY KEY,
        tool_execution_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        action TEXT NOT NULL CHECK (action IN ('create', 'edit', 'delete', 'restore')),
        before_exists INTEGER NOT NULL CHECK (before_exists IN (0, 1)),
        before_content BLOB,
        before_hash TEXT,
        expected_after_exists INTEGER NOT NULL CHECK (expected_after_exists IN (0, 1)),
        expected_after_hash TEXT,
        after_hash TEXT,
        status TEXT NOT NULL CHECK (
            status IN ('pending', 'applied', 'failed', 'uncertain', 'restored')
        ),
        reverses_id TEXT,
        created_at TEXT NOT NULL,
        completed_at TEXT,
        FOREIGN KEY (tool_execution_id) REFERENCES tool_executions(id) ON DELETE RESTRICT,
        FOREIGN KEY (reverses_id) REFERENCES file_history(id) ON DELETE RESTRICT,
        UNIQUE (tool_execution_id, relative_path),
        CHECK (
            (before_exists = 1 AND before_content IS NOT NULL AND before_hash IS NOT NULL)
            OR (before_exists = 0 AND before_content IS NULL AND before_hash IS NULL)
        ),
        CHECK (
            (expected_after_exists = 0 AND expected_after_hash IS NULL)
            OR (expected_after_exists = 1 AND expected_after_hash IS NOT NULL)
        ),
        CHECK (
            (action = 'restore' AND reverses_id IS NOT NULL)
            OR (action != 'restore' AND reverses_id IS NULL)
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_file_history_path_created
    ON file_history(relative_path, created_at)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_file_history_applied_restore
    ON file_history(reverses_id)
    WHERE action = 'restore' AND status = 'applied'
    """,
    """
    CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        scope TEXT NOT NULL CHECK (scope IN ('workspace', 'global')),
        workspace_id TEXT,
        type TEXT NOT NULL CHECK (type IN ('semantic', 'episodic', 'procedural')),
        content_json TEXT NOT NULL,
        source_run_id TEXT,
        status TEXT NOT NULL CHECK (status IN ('active', 'invalidated')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE RESTRICT,
        FOREIGN KEY (source_run_id) REFERENCES runs(id) ON DELETE RESTRICT,
        CHECK (
            (scope = 'workspace' AND workspace_id IS NOT NULL)
            OR (scope = 'global' AND workspace_id IS NULL)
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_memories_workspace_lookup
    ON memories(workspace_id, status, type, updated_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_memories_global_lookup
    ON memories(scope, status, updated_at)
    """,
)


class StorageError(RuntimeError):
    """Raised when local SQLite storage initialization or operations fail."""


def utc_now_iso() -> str:
    """Return the current UTC timestamp in one consistent ISO 8601 format."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def init_checkpoint_db_path(data_dir: Path) -> Path:
    """Ensure the local data directory exists and return the checkpoints DB path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "checkpoints.sqlite3"


class ApplicationDatabase:
    """Manages one serialized ``aiosqlite`` connection for application records."""

    def __init__(self, db_path: Path, *, busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS) -> None:
        """Store database path and busy timeout without opening it yet."""
        self.db_path = db_path
        self.busy_timeout_ms = busy_timeout_ms
        self._conn: aiosqlite.Connection | None = None
        self._tx_lock = asyncio.Lock()

    async def open(self) -> None:
        """Open the SQLite connection, apply pragmas, and run pending migrations."""
        if self._conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON")
            await conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
            await conn.execute("PRAGMA journal_mode = WAL")
            self._conn = conn
            await self._migrate()
        except BaseException:
            self._conn = None
            await conn.close()
            raise

    async def close(self) -> None:
        """Close the SQLite connection cleanly (idempotent)."""
        if self._conn is None:
            return
        await self._conn.close()
        self._conn = None

    async def __aenter__(self) -> Self:
        """Open and migrate the database when entering an async context."""
        await self.open()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close the database when exiting an async context."""
        await self.close()

    @property
    def connection(self) -> aiosqlite.Connection:
        """Return the active connection or raise if not opened."""
        if self._conn is None:
            raise StorageError("ApplicationDatabase is not open.")
        return self._conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize a short ``BEGIN IMMEDIATE`` write transaction on this connection."""
        async with self._tx_lock:
            conn = self.connection
            try:
                await conn.execute("BEGIN IMMEDIATE")
                yield conn
            except BaseException:
                if conn.in_transaction:
                    with contextlib.suppress(sqlite3.OperationalError):
                        await conn.execute("ROLLBACK")
                raise
            else:
                await conn.execute("COMMIT")

    async def _migrate(self) -> None:
        """Apply versioned schema migrations using SQLite ``user_version``."""
        async with self.transaction() as conn:
            cursor = await conn.execute("PRAGMA user_version")
            row = await cursor.fetchone()
            current_version = int(row[0]) if row is not None else 0
            if current_version > SCHEMA_VERSION:
                raise StorageError(
                    f"Database schema version {current_version} is newer than "
                    f"supported version {SCHEMA_VERSION}."
                )
            if current_version < 1:
                for statement in MIGRATION_V1_STATEMENTS:
                    await conn.execute(statement)
                await conn.execute("PRAGMA user_version = 1")

    async def list_tables(self) -> list[str]:
        """Return sorted names of application tables in SQLite."""
        cursor = await self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
        rows = await cursor.fetchall()
        return [str(row[0]) for row in rows]
