"""SQLite operation receipts and persisted permission decisions.

Stores durable records in ``tool_executions`` and ``permission_decisions`` so
approvals, denials, clarifications, and completed side effects survive restart
and cannot be silently replayed with altered arguments.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from coding_agent.storage.database import ApplicationDatabase, StorageError, utc_now_iso
from coding_agent.workspace.permissions import compute_arguments_hash, sanitize_arguments

ToolStatus = Literal[
    "proposed",
    "waiting_approval",
    "waiting_input",
    "running",
    "succeeded",
    "failed",
    "denied",
    "cancelled",
    "uncertain",
]
DecisionValue = Literal["allow", "deny", "approve", "reject"]
DecisionSource = Literal["policy", "developer"]

ALLOWED_TOOL_TRANSITIONS: dict[ToolStatus, frozenset[ToolStatus]] = {
    "proposed": frozenset(
        {
            "waiting_approval",
            "waiting_input",
            "running",
            "succeeded",
            "denied",
            "failed",
            "cancelled",
            "uncertain",
        }
    ),
    "waiting_approval": frozenset(
        {"running", "succeeded", "denied", "failed", "cancelled", "uncertain"}
    ),
    "waiting_input": frozenset(
        {"running", "waiting_approval", "succeeded", "denied", "failed", "cancelled", "uncertain"}
    ),
    "running": frozenset({"succeeded", "failed", "cancelled", "uncertain"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "denied": frozenset(),
    "cancelled": frozenset(),
    "uncertain": frozenset(),
}


class ReceiptConflictError(StorageError):
    """Raised when a replayed operation ID conflicts with stored identity or args."""


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Durable receipt row for one proposed or executed tool call."""

    id: str
    run_id: str
    tool_call_id: str
    parent_tool_execution_id: str | None
    tool_name: str
    arguments_json: str
    arguments_hash: str
    status: ToolStatus
    result_json: str | None
    error: str | None
    exit_code: int | None
    created_at: str
    started_at: str | None
    finished_at: str | None


@dataclass(frozen=True)
class PermissionDecisionRecord:
    """Persisted policy or developer authorization decision for one tool call."""

    id: str
    tool_execution_id: str
    arguments_hash: str
    decision: DecisionValue
    decision_source: DecisionSource
    reason: str | None
    created_at: str


def _row_to_tool(row: sqlite3.Row) -> ToolExecutionRecord:
    """Convert a SQLite row into a typed ``ToolExecutionRecord``."""
    return ToolExecutionRecord(
        id=row["id"],
        run_id=row["run_id"],
        tool_call_id=row["tool_call_id"],
        parent_tool_execution_id=row["parent_tool_execution_id"],
        tool_name=row["tool_name"],
        arguments_json=row["arguments_json"],
        arguments_hash=row["arguments_hash"],
        status=row["status"],
        result_json=row["result_json"],
        error=row["error"],
        exit_code=row["exit_code"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )


def _row_to_decision(row: sqlite3.Row) -> PermissionDecisionRecord:
    """Convert a SQLite row into a typed ``PermissionDecisionRecord``."""
    return PermissionDecisionRecord(
        id=row["id"],
        tool_execution_id=row["tool_execution_id"],
        arguments_hash=row["arguments_hash"],
        decision=row["decision"],
        decision_source=row["decision_source"],
        reason=row["reason"],
        created_at=row["created_at"],
    )


class ReceiptService:
    """Persists tool proposals, exact approval bindings, and execution outcomes."""

    def __init__(self, db: ApplicationDatabase) -> None:
        """Bind service to an open ``ApplicationDatabase``."""
        self.db = db

    async def record_proposal(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        parent_tool_execution_id: str | None = None,
    ) -> ToolExecutionRecord:
        """Insert or reuse a stable tool proposal receipt.

        Raises ``ReceiptConflictError`` if the same ``(run_id, tool_call_id)``
        scope is replayed with a different tool name or argument fingerprint.
        """
        args_hash = compute_arguments_hash(arguments)
        sanitized_json = json.dumps(sanitize_arguments(arguments), sort_keys=True, default=str)
        now = utc_now_iso()

        async with self.db.transaction() as conn:
            if parent_tool_execution_id is None:
                cursor = await conn.execute(
                    "SELECT * FROM tool_executions "
                    "WHERE run_id = ? AND tool_call_id = ? AND parent_tool_execution_id IS NULL",
                    (run_id, tool_call_id),
                )
            else:
                cursor = await conn.execute(
                    "SELECT * FROM tool_executions "
                    "WHERE run_id = ? AND tool_call_id = ? AND parent_tool_execution_id = ?",
                    (run_id, tool_call_id, parent_tool_execution_id),
                )
            existing = await cursor.fetchone()
            if existing is not None:
                if existing["tool_name"] != tool_name or existing["arguments_hash"] != args_hash:
                    raise ReceiptConflictError(
                        f"Tool call '{tool_call_id}' replayed with conflicting tool or arguments."
                    )
                return _row_to_tool(existing)

            op_id = str(uuid.uuid4())
            await conn.execute(
                "INSERT INTO tool_executions ("
                "id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
                "arguments_json, arguments_hash, status, result_json, error, exit_code, "
                "created_at, started_at, finished_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, 'proposed', NULL, NULL, NULL, ?, NULL, NULL)",
                (
                    op_id,
                    run_id,
                    tool_call_id,
                    parent_tool_execution_id,
                    tool_name,
                    sanitized_json,
                    args_hash,
                    now,
                ),
            )
            fetch = await conn.execute("SELECT * FROM tool_executions WHERE id = ?", (op_id,))
            row = await fetch.fetchone()
            assert row is not None
            return _row_to_tool(row)

    async def get_root_tool(self, *, run_id: str, tool_call_id: str) -> ToolExecutionRecord | None:
        """Fetch a primary (non-delegated) tool receipt by run and tool call ID."""
        cursor = await self.db.connection.execute(
            "SELECT * FROM tool_executions "
            "WHERE run_id = ? AND tool_call_id = ? AND parent_tool_execution_id IS NULL",
            (run_id, tool_call_id),
        )
        row = await cursor.fetchone()
        return _row_to_tool(row) if row is not None else None

    async def record_decision(
        self,
        *,
        tool_execution_id: str,
        arguments_hash: str,
        decision: DecisionValue,
        decision_source: DecisionSource,
        reason: str | None = None,
        decision_id: str | None = None,
    ) -> PermissionDecisionRecord:
        """Persist a policy or developer decision bound to exact ``arguments_hash``.

        Rejects mismatched argument hashes and prevents developer approval from
        overriding an earlier hard policy denial.
        """
        dec_id = decision_id or str(uuid.uuid4())
        now = utc_now_iso()
        async with self.db.transaction() as conn:
            tool_cursor = await conn.execute(
                "SELECT * FROM tool_executions WHERE id = ?",
                (tool_execution_id,),
            )
            tool_row = await tool_cursor.fetchone()
            if tool_row is None:
                raise ReceiptConflictError(f"Tool execution '{tool_execution_id}' does not exist.")
            if tool_row["arguments_hash"] != arguments_hash:
                raise ReceiptConflictError(
                    "Decision arguments_hash does not match proposed tool arguments."
                )

            # A developer approval can never override a hard policy denial.
            if decision_source == "developer" and decision == "approve":
                deny_cursor = await conn.execute(
                    "SELECT 1 FROM permission_decisions "
                    "WHERE tool_execution_id = ? AND decision_source = 'policy' "
                    "AND decision = 'deny' LIMIT 1",
                    (tool_execution_id,),
                )
                if await deny_cursor.fetchone() is not None:
                    raise ReceiptConflictError(
                        "Developer approval cannot override a hard policy denial."
                    )

            existing_cursor = await conn.execute(
                "SELECT * FROM permission_decisions WHERE id = ?",
                (dec_id,),
            )
            existing = await existing_cursor.fetchone()
            if existing is not None:
                if (
                    existing["tool_execution_id"] != tool_execution_id
                    or existing["arguments_hash"] != arguments_hash
                    or existing["decision"] != decision
                    or existing["decision_source"] != decision_source
                ):
                    raise ReceiptConflictError(
                        f"Decision ID '{dec_id}' already exists with different payload."
                    )
                return _row_to_decision(existing)

            await conn.execute(
                "INSERT INTO permission_decisions ("
                "id, tool_execution_id, arguments_hash, decision, decision_source, reason, "
                "created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dec_id, tool_execution_id, arguments_hash, decision, decision_source, reason, now),
            )
            created = await conn.execute(
                "SELECT * FROM permission_decisions WHERE id = ?",
                (dec_id,),
            )
            row = await created.fetchone()
            assert row is not None
            return _row_to_decision(row)

    async def get_latest_developer_decision(
        self,
        tool_execution_id: str,
    ) -> PermissionDecisionRecord | None:
        """Return the most recent developer decision recorded for one operation."""
        cursor = await self.db.connection.execute(
            "SELECT * FROM permission_decisions "
            "WHERE tool_execution_id = ? AND decision_source = 'developer' "
            "ORDER BY created_at DESC LIMIT 1",
            (tool_execution_id,),
        )
        row = await cursor.fetchone()
        return _row_to_decision(row) if row is not None else None

    async def transition_tool(
        self,
        *,
        tool_execution_id: str,
        new_status: ToolStatus,
        result: Any | None = None,
        error: str | None = None,
        exit_code: int | None = None,
    ) -> ToolExecutionRecord:
        """Update status and optional outcome on one tool receipt."""
        now = utc_now_iso()
        started_at = now if new_status == "running" else None
        finished_at = now if new_status in {"succeeded", "failed", "denied", "cancelled"} else None
        result_json = json.dumps(result, default=str) if result is not None else None

        async with self.db.transaction() as conn:
            cursor = await conn.execute(
                "SELECT * FROM tool_executions WHERE id = ?",
                (tool_execution_id,),
            )
            current = await cursor.fetchone()
            if current is None:
                raise ReceiptConflictError(f"Tool execution '{tool_execution_id}' does not exist.")
            current_status: ToolStatus = current["status"]
            if new_status == current_status:
                return _row_to_tool(current)
            if new_status not in ALLOWED_TOOL_TRANSITIONS[current_status]:
                raise ReceiptConflictError(
                    f"Invalid receipt transition: '{current_status}' -> '{new_status}'."
                )
            await conn.execute(
                "UPDATE tool_executions SET "
                "status = ?, result_json = COALESCE(?, result_json), "
                "error = COALESCE(?, error), exit_code = COALESCE(?, exit_code), "
                "started_at = COALESCE(started_at, ?), finished_at = COALESCE(?, finished_at) "
                "WHERE id = ?",
                (
                    new_status,
                    result_json,
                    error,
                    exit_code,
                    started_at,
                    finished_at,
                    tool_execution_id,
                ),
            )
            updated = await conn.execute(
                "SELECT * FROM tool_executions WHERE id = ?",
                (tool_execution_id,),
            )
            row = await updated.fetchone()
            assert row is not None
            return _row_to_tool(row)
