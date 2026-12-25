"""Safe session/mode/provider switching and restart recovery inspection."""

from __future__ import annotations

from dataclasses import dataclass

from coding_agent.config.schema import AgentMode
from coding_agent.storage.database import ApplicationDatabase
from coding_agent.storage.sessions import SessionRecord, SessionService


class SessionSwitchError(RuntimeError):
    """Raised when switching session, mode, or provider would disrupt an active run."""


@dataclass(frozen=True)
class RecoveryReport:
    """Snapshot of unresolved runs, uncertain tools, and pending file history."""

    workspace_id: str
    active_run_id: str | None
    active_status: str | None
    uncertain_tool_ids: tuple[str, ...]
    pending_file_history_ids: tuple[str, ...]

    @property
    def is_clean(self) -> bool:
        """Return True when no unresolved run or pending operation exists."""
        return (
            self.active_run_id is None
            and not self.uncertain_tool_ids
            and not self.pending_file_history_ids
        )


class SessionSwitcher:
    """Guards session, mode, and provider changes against unresolved runs."""

    def __init__(self, db: ApplicationDatabase) -> None:
        """Bind switcher to an open ``ApplicationDatabase``."""
        self.db = db
        self.sessions = SessionService(db)

    async def inspect_recovery(self, workspace_id: str) -> RecoveryReport:
        """Inspect unresolved runs, uncertain tool calls, and pending snapshots."""
        run_cursor = await self.db.connection.execute(
            "SELECT id, status FROM runs WHERE workspace_id = ? AND status IN "
            "('running', 'waiting_approval', 'waiting_input', 'uncertain') LIMIT 1",
            (workspace_id,),
        )
        run_row = await run_cursor.fetchone()
        active_run_id = str(run_row["id"]) if run_row is not None else None
        active_status = str(run_row["status"]) if run_row is not None else None

        tool_cursor = await self.db.connection.execute(
            "SELECT te.id FROM tool_executions te "
            "JOIN runs r ON r.id = te.run_id "
            "WHERE r.workspace_id = ? AND te.status = 'uncertain' ORDER BY te.created_at",
            (workspace_id,),
        )
        uncertain_tools = tuple(str(row["id"]) for row in await tool_cursor.fetchall())

        fh_cursor = await self.db.connection.execute(
            "SELECT fh.id FROM file_history fh "
            "JOIN tool_executions te ON te.id = fh.tool_execution_id "
            "JOIN runs r ON r.id = te.run_id "
            "WHERE r.workspace_id = ? AND fh.status = 'pending' ORDER BY fh.created_at",
            (workspace_id,),
        )
        pending_fh = tuple(str(row["id"]) for row in await fh_cursor.fetchall())

        return RecoveryReport(
            workspace_id=workspace_id,
            active_run_id=active_run_id,
            active_status=active_status,
            uncertain_tool_ids=uncertain_tools,
            pending_file_history_ids=pending_fh,
        )

    async def _require_clean_workspace(self, workspace_id: str, action: str) -> None:
        """Raise ``SessionSwitchError`` if any active or unresolved run exists."""
        report = await self.inspect_recovery(workspace_id)
        if report.active_run_id is not None:
            raise SessionSwitchError(
                f"Cannot {action} while run '{report.active_run_id}' is "
                f"'{report.active_status}'. Resolve or cancel it first."
            )
        if report.uncertain_tool_ids:
            raise SessionSwitchError(
                f"Cannot {action} while {len(report.uncertain_tool_ids)} uncertain tool "
                "receipt(s) remain unresolved."
            )
        if report.pending_file_history_ids:
            raise SessionSwitchError(
                f"Cannot {action} while {len(report.pending_file_history_ids)} pending file "
                "history snapshot(s) remain unresolved."
            )

    async def switch_session(
        self,
        *,
        workspace_id: str,
        target_session_id: str,
    ) -> SessionRecord:
        """Switch to another session inside the same workspace when idle."""
        await self._require_clean_workspace(workspace_id, "switch sessions")
        session = await self.sessions.get_session(target_session_id, workspace_id=workspace_id)
        if session is None:
            raise SessionSwitchError(
                f"Session '{target_session_id}' does not belong to this workspace."
            )
        return session

    async def _atomic_session_update(
        self,
        *,
        workspace_id: str,
        session_id: str,
        column: str,
        value: str,
        action: str,
    ) -> None:
        """Check workspace idle status and update session inside one transaction."""
        async with self.db.transaction() as conn:
            active_cur = await conn.execute(
                "SELECT id, status FROM runs WHERE workspace_id = ? AND status IN "
                "('running', 'waiting_approval', 'waiting_input', 'uncertain') LIMIT 1",
                (workspace_id,),
            )
            active = await active_cur.fetchone()
            if active is not None:
                raise SessionSwitchError(
                    f"Cannot {action} while run '{active['id']}' is "
                    f"'{active['status']}'. Resolve or cancel it first."
                )
            uncertain_cur = await conn.execute(
                "SELECT te.id FROM tool_executions te "
                "JOIN runs r ON r.id = te.run_id "
                "WHERE r.workspace_id = ? AND te.status = 'uncertain' LIMIT 1",
                (workspace_id,),
            )
            if await uncertain_cur.fetchone() is not None:
                raise SessionSwitchError(
                    f"Cannot {action} while uncertain tool receipts remain unresolved."
                )
            pending_fh_cur = await conn.execute(
                "SELECT fh.id FROM file_history fh "
                "JOIN tool_executions te ON te.id = fh.tool_execution_id "
                "JOIN runs r ON r.id = te.run_id "
                "WHERE r.workspace_id = ? AND fh.status = 'pending' LIMIT 1",
                (workspace_id,),
            )
            if await pending_fh_cur.fetchone() is not None:
                raise SessionSwitchError(
                    f"Cannot {action} while pending file history snapshots remain unresolved."
                )
            cursor = await conn.execute(
                f"UPDATE sessions SET {column} = ? WHERE id = ? AND workspace_id = ?",
                (value, session_id, workspace_id),
            )
            if cursor.rowcount != 1:
                raise SessionSwitchError(f"Session '{session_id}' not found in workspace.")

    async def switch_mode(
        self,
        *,
        workspace_id: str,
        session_id: str,
        new_mode: AgentMode,
    ) -> None:
        """Update session mode atomically only when no run is active or unresolved."""
        await self._atomic_session_update(
            workspace_id=workspace_id,
            session_id=session_id,
            column="mode",
            value=new_mode,
            action="switch modes",
        )

    async def switch_model(
        self,
        *,
        workspace_id: str,
        session_id: str,
        new_model: str,
    ) -> None:
        """Update session model atomically only when no run is active or unresolved."""
        await self._atomic_session_update(
            workspace_id=workspace_id,
            session_id=session_id,
            column="model",
            value=new_model,
            action="switch models/providers",
        )
