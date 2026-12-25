"""Workspace, session, run reservation, and cross-process execution claims."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from coding_agent.config.schema import AgentMode
from coding_agent.storage.database import ApplicationDatabase, StorageError, utc_now_iso

RunStatus = Literal[
    "running",
    "waiting_approval",
    "waiting_input",
    "succeeded",
    "failed",
    "cancelled",
    "uncertain",
]

ACTIVE_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {"running", "waiting_approval", "waiting_input", "uncertain"}
)
TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset({"succeeded", "failed", "cancelled"})


class RunConflictError(StorageError):
    """Raised when a competing workspace run, claim, or config mismatch occurs."""


@dataclass(frozen=True)
class WorkspaceRecord:
    """Canonical registered local workspace."""

    id: str
    root_path: str
    created_at: str


@dataclass(frozen=True)
class SessionRecord:
    """Persistent coding session whose ID is also the LangGraph thread_id."""

    id: str
    workspace_id: str
    title: str
    model: str
    mode: AgentMode
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class RunRecord:
    """Individual user-request execution tied to one session and workspace."""

    id: str
    session_id: str
    workspace_id: str
    model: str
    mode: AgentMode
    config_hash: str
    owner_token: str | None
    owner_process_identity: str | None
    status: RunStatus
    error: str | None
    started_at: str
    updated_at: str
    finished_at: str | None


@dataclass(frozen=True)
class ExecutionClaim:
    """Proof of exclusive execution ownership for one active run invocation."""

    run_id: str
    owner_token: str
    owner_process_identity: str


def compute_config_hash(config_summary: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of non-secret run configuration."""
    canonical = json.dumps(config_summary, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def current_process_identity() -> str:
    """Return a local process identity token containing PID and instance salt."""
    return f"pid:{os.getpid()}"


class SessionService:
    """Manages workspaces, sessions, active-workspace runs, and ownership claims."""

    def __init__(self, db: ApplicationDatabase) -> None:
        """Bind the service to an open ``ApplicationDatabase``."""
        self.db = db

    async def get_or_create_workspace(self, root_path: Path) -> WorkspaceRecord:
        """Register or return the workspace record for a canonical directory."""
        canonical = str(root_path.resolve())
        async with self.db.transaction() as conn:
            cursor = await conn.execute(
                "SELECT id, root_path, created_at FROM workspaces WHERE root_path = ?",
                (canonical,),
            )
            row = await cursor.fetchone()
            if row is not None:
                return WorkspaceRecord(
                    id=row["id"], root_path=row["root_path"], created_at=row["created_at"]
                )

            workspace_id = str(uuid.uuid4())
            now = utc_now_iso()
            await conn.execute(
                "INSERT INTO workspaces (id, root_path, created_at) VALUES (?, ?, ?)",
                (workspace_id, canonical, now),
            )
            return WorkspaceRecord(id=workspace_id, root_path=canonical, created_at=now)

    async def create_session(
        self,
        *,
        workspace_id: str,
        title: str,
        model: str,
        mode: AgentMode,
    ) -> SessionRecord:
        """Create a new coding session whose ``id`` serves as LangGraph ``thread_id``."""
        session_id = str(uuid.uuid4())
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            await conn.execute(
                "INSERT INTO sessions "
                "(id, workspace_id, title, model, mode, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, workspace_id, title, model, mode, now, now),
            )
        return SessionRecord(
            id=session_id,
            workspace_id=workspace_id,
            title=title,
            model=model,
            mode=mode,
            created_at=now,
            updated_at=now,
        )

    async def list_sessions(self, workspace_id: str) -> list[SessionRecord]:
        """Return sessions for one workspace ordered most recently updated first."""
        cursor = await self.db.connection.execute(
            "SELECT id, workspace_id, title, model, mode, created_at, updated_at "
            "FROM sessions WHERE workspace_id = ? ORDER BY updated_at DESC",
            (workspace_id,),
        )
        rows = await cursor.fetchall()
        return [
            SessionRecord(
                id=row["id"],
                workspace_id=row["workspace_id"],
                title=row["title"],
                model=row["model"],
                mode=row["mode"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    async def get_session(
        self, session_id: str, *, workspace_id: str | None = None
    ) -> SessionRecord | None:
        """Fetch one session, optionally enforcing that it belongs to ``workspace_id``."""
        if workspace_id is None:
            cursor = await self.db.connection.execute(
                "SELECT id, workspace_id, title, model, mode, created_at, updated_at "
                "FROM sessions WHERE id = ?",
                (session_id,),
            )
        else:
            cursor = await self.db.connection.execute(
                "SELECT id, workspace_id, title, model, mode, created_at, updated_at "
                "FROM sessions WHERE id = ? AND workspace_id = ?",
                (session_id, workspace_id),
            )
        row = await cursor.fetchone()
        if row is None:
            return None
        return SessionRecord(
            id=row["id"],
            workspace_id=row["workspace_id"],
            title=row["title"],
            model=row["model"],
            mode=row["mode"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def start_run(
        self,
        *,
        session_id: str,
        workspace_id: str,
        model: str,
        mode: AgentMode,
        config_hash: str,
        process_identity: str | None = None,
    ) -> tuple[RunRecord, ExecutionClaim]:
        """Atomically reserve the workspace and claim ownership of a new run.

        Raises
        ------
        RunConflictError
            If another run is already active, waiting, or uncertain in this workspace.
        """
        run_id = str(uuid.uuid4())
        owner_token = str(uuid.uuid4())
        proc_id = process_identity or current_process_identity()
        now = utc_now_iso()
        try:
            async with self.db.transaction() as conn:
                await conn.execute(
                    "INSERT INTO runs ("
                    "id, session_id, workspace_id, model, mode, config_hash, "
                    "owner_token, owner_process_identity, status, error, "
                    "started_at, updated_at, finished_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', NULL, ?, ?, NULL)",
                    (
                        run_id,
                        session_id,
                        workspace_id,
                        model,
                        mode,
                        config_hash,
                        owner_token,
                        proc_id,
                        now,
                        now,
                    ),
                )
                await conn.execute(
                    "UPDATE sessions SET model = ?, mode = ?, updated_at = ? WHERE id = ?",
                    (model, mode, now, session_id),
                )
        except sqlite3.IntegrityError as exc:
            raise RunConflictError(
                f"Cannot start a new run in workspace '{workspace_id}': "
                "an active, waiting, or uncertain run already holds the reservation."
            ) from exc

        record = RunRecord(
            id=run_id,
            session_id=session_id,
            workspace_id=workspace_id,
            model=model,
            mode=mode,
            config_hash=config_hash,
            owner_token=owner_token,
            owner_process_identity=proc_id,
            status="running",
            error=None,
            started_at=now,
            updated_at=now,
            finished_at=None,
        )
        return record, ExecutionClaim(
            run_id=run_id,
            owner_token=owner_token,
            owner_process_identity=proc_id,
        )

    async def get_run(self, run_id: str) -> RunRecord | None:
        """Load one run record by ID."""
        cursor = await self.db.connection.execute(
            "SELECT * FROM runs WHERE id = ?",
            (run_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return _row_to_run(row)

    async def claim_run(
        self,
        *,
        run_id: str,
        expected_config_hash: str,
        process_identity: str | None = None,
    ) -> ExecutionClaim:
        """Atomically claim an unowned waiting/uncertain run for resume.

        Never expires an existing claim solely based on elapsed time. Fails
        closed if another owner still holds the claim or if ``config_hash`` differs.
        """
        owner_token = str(uuid.uuid4())
        proc_id = process_identity or current_process_identity()
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            cursor = await conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,))
            row = await cursor.fetchone()
            if row is None:
                raise RunConflictError(f"Run '{run_id}' does not exist.")
            if row["config_hash"] != expected_config_hash:
                raise RunConflictError(
                    f"Run '{run_id}' configuration hash mismatch; "
                    "refusing to resume under changed settings."
                )
            if row["status"] in TERMINAL_RUN_STATUSES:
                raise RunConflictError(f"Run '{run_id}' is already terminal ({row['status']}).")

            update_cursor = await conn.execute(
                "UPDATE runs SET owner_token = ?, owner_process_identity = ?, updated_at = ? "
                "WHERE id = ? AND owner_token IS NULL AND owner_process_identity IS NULL",
                (owner_token, proc_id, now, run_id),
            )
            if update_cursor.rowcount != 1:
                raise RunConflictError(
                    f"Run '{run_id}' is already claimed by '{row['owner_process_identity']}'."
                )

        return ExecutionClaim(
            run_id=run_id,
            owner_token=owner_token,
            owner_process_identity=proc_id,
        )

    async def transition_run(
        self,
        *,
        claim: ExecutionClaim,
        new_status: RunStatus,
        error: str | None = None,
        release_claim: bool = False,
    ) -> RunRecord:
        """Transition a run only if the caller still holds its exact execution claim."""
        now = utc_now_iso()
        finished_at = now if new_status in TERMINAL_RUN_STATUSES else None
        next_owner_token = None if release_claim else claim.owner_token
        next_proc_id = None if release_claim else claim.owner_process_identity

        async with self.db.transaction() as conn:
            cursor = await conn.execute(
                "UPDATE runs SET status = ?, error = ?, owner_token = ?, "
                "owner_process_identity = ?, updated_at = ?, finished_at = ? "
                "WHERE id = ? AND owner_token = ?",
                (
                    new_status,
                    error,
                    next_owner_token,
                    next_proc_id,
                    now,
                    finished_at,
                    claim.run_id,
                    claim.owner_token,
                ),
            )
            if cursor.rowcount != 1:
                raise RunConflictError(
                    f"Execution claim rejected for run '{claim.run_id}': "
                    "caller is not current owner."
                )
            row_cursor = await conn.execute("SELECT * FROM runs WHERE id = ?", (claim.run_id,))
            row = await row_cursor.fetchone()
            assert row is not None
            return _row_to_run(row)


def _row_to_run(row: sqlite3.Row) -> RunRecord:
    """Convert a SQLite row into a typed ``RunRecord``."""
    return RunRecord(
        id=row["id"],
        session_id=row["session_id"],
        workspace_id=row["workspace_id"],
        model=row["model"],
        mode=row["mode"],
        config_hash=row["config_hash"],
        owner_token=row["owner_token"],
        owner_process_identity=row["owner_process_identity"],
        status=row["status"],
        error=row["error"],
        started_at=row["started_at"],
        updated_at=row["updated_at"],
        finished_at=row["finished_at"],
    )
