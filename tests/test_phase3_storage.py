"""Focused Phase 3 tests for SQLite schema, sessions, messages, and cross-process claims."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from coding_agent.storage import (
    ApplicationDatabase,
    MessageService,
    RunConflictError,
    SessionService,
    StorageError,
    compute_config_hash,
    init_checkpoint_db_path,
    utc_now_iso,
)

EXPECTED_TABLES = [
    "file_history",
    "memories",
    "messages",
    "permission_decisions",
    "runs",
    "sessions",
    "tool_executions",
    "workspaces",
]


@pytest.mark.asyncio
async def test_migrations_create_exact_eight_tables_and_separate_checkpointer(
    tmp_path: Path,
) -> None:
    """Confirm exactly 8 application tables exist and checkpoints DB is separate."""
    app_db_path = tmp_path / "application.sqlite3"
    cp_db_path = init_checkpoint_db_path(tmp_path)

    async with ApplicationDatabase(app_db_path) as db:
        assert await db.list_tables() == EXPECTED_TABLES
        cursor = await db.connection.execute("PRAGMA foreign_keys")
        fk_row = await cursor.fetchone()
        assert fk_row is not None and int(fk_row[0]) == 1

    async with AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer:
        await checkpointer.setup()

    assert app_db_path.exists()
    assert cp_db_path.exists()
    assert app_db_path != cp_db_path


@pytest.mark.asyncio
async def test_workspace_session_isolation_and_restart_persistence(tmp_path: Path) -> None:
    """Verify sessions persist across close/reopen and stay isolated by workspace."""
    db_path = tmp_path / "application.sqlite3"
    ws_a_path = tmp_path / "ws_a"
    ws_b_path = tmp_path / "ws_b"
    ws_a_path.mkdir()
    ws_b_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        svc = SessionService(db)
        ws_a = await svc.get_or_create_workspace(ws_a_path)
        ws_b = await svc.get_or_create_workspace(ws_b_path)
        assert (await svc.get_or_create_workspace(ws_a_path)).id == ws_a.id

        sess = await svc.create_session(
            workspace_id=ws_a.id,
            title="Fix auth bug",
            model="openai:gpt-4o-mini",
            mode="build",
        )
        assert await svc.get_session(sess.id, workspace_id=ws_b.id) is None
        saved_id = sess.id

    # Reopen to simulate process restart.
    async with ApplicationDatabase(db_path) as db:
        svc = SessionService(db)
        reloaded = await svc.get_session(saved_id, workspace_id=ws_a.id)
        assert reloaded is not None
        assert reloaded.title == "Fix auth bug"
        assert len(await svc.list_sessions(ws_a.id)) == 1
        assert len(await svc.list_sessions(ws_b.id)) == 0


@pytest.mark.asyncio
async def test_messages_ordering_and_idempotent_redelivery(tmp_path: Path) -> None:
    """Verify sequence ordering and duplicate-delivery protection by stable ID."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "ws"
    ws_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Chat",
            model="openai:gpt-4o-mini",
            mode="ask",
        )
        cfg_hash = compute_config_hash({"model": "openai:gpt-4o-mini", "mode": "ask"})
        run, claim = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="openai:gpt-4o-mini",
            mode="ask",
            config_hash=cfg_hash,
        )

        m1 = await messages.append_message(
            session_id=sess.id,
            run_id=run.id,
            role="user",
            content="Where is login?",
            message_id="msg-1",
        )
        # Re-delivering exact same message ID returns the original without duplicating.
        m1_dup = await messages.append_message(
            session_id=sess.id,
            run_id=run.id,
            role="user",
            content="Where is login?",
            message_id="msg-1",
        )
        assert m1_dup == m1

        # Conflicting payload for an existing message ID is rejected.
        with pytest.raises(StorageError, match="different payload"):
            await messages.append_message(
                session_id=sess.id,
                run_id=run.id,
                role="user",
                content="Altered content",
                message_id="msg-1",
            )

        await messages.append_message(
            session_id=sess.id,
            run_id=run.id,
            role="assistant",
            content="In auth.py.",
            message_id="msg-2",
        )
        await sessions.transition_run(claim=claim, new_status="succeeded", release_claim=True)

        history = await messages.list_messages(sess.id)
        assert [m.sequence for m in history] == [1, 2]
        assert [m.id for m in history] == ["msg-1", "msg-2"]


@pytest.mark.asyncio
async def test_tool_and_file_history_constraints(tmp_path: Path) -> None:
    """Enforce root/child tool uniqueness, parent FK, permissions, and restore uniqueness."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "ws"
    ws_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Constraints",
            model="openai:gpt-4o-mini",
            mode="build",
        )
        cfg_hash = compute_config_hash({"model": "openai:gpt-4o-mini", "mode": "build"})
        run, _ = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="openai:gpt-4o-mini",
            mode="build",
            config_hash=cfg_hash,
        )
        now = utc_now_iso()

        # Root tool call succeeds once; duplicate (run_id, tool_call_id) fails.
        await db.connection.execute(
            "INSERT INTO tool_executions "
            "(id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
            "arguments_json, arguments_hash, status, created_at) "
            "VALUES ('t-root', ?, 'call-1', NULL, 'task', '{}', 'h1', 'succeeded', ?)",
            (run.id, now),
        )
        with pytest.raises(sqlite3.IntegrityError):
            await db.connection.execute(
                "INSERT INTO tool_executions "
                "(id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
                "arguments_json, arguments_hash, status, created_at) "
                "VALUES ('t-root-dup', ?, 'call-1', NULL, 'task', '{}', 'h1', 'proposed', ?)",
                (run.id, now),
            )

        # Child tool call with same tool_call_id under parent is allowed once.
        await db.connection.execute(
            "INSERT INTO tool_executions "
            "(id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
            "arguments_json, arguments_hash, status, created_at) "
            "VALUES ('t-child-1', ?, 'call-1', 't-root', 'read_file', '{}', 'h2', 'succeeded', ?)",
            (run.id, now),
        )
        with pytest.raises(sqlite3.IntegrityError):
            await db.connection.execute(
                "INSERT INTO tool_executions "
                "(id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
                "arguments_json, arguments_hash, status, created_at) "
                "VALUES ('t-child-dup', ?, 'call-1', 't-root', 'read_file', "
                "'{}', 'h2', 'proposed', ?)",
                (run.id, now),
            )

        # Developer cannot record 'allow'; policy cannot record 'approve'.
        with pytest.raises(sqlite3.IntegrityError):
            await db.connection.execute(
                "INSERT INTO permission_decisions "
                "(id, tool_execution_id, arguments_hash, decision, decision_source, created_at) "
                "VALUES ('p-bad', 't-root', 'h1', 'allow', 'developer', ?)",
                (now,),
            )

        # file_history: allow failed restore + one applied restore, reject second applied restore.
        await db.connection.execute(
            "INSERT INTO file_history "
            "(id, tool_execution_id, relative_path, action, before_exists, before_content, "
            "before_hash, expected_after_exists, expected_after_hash, after_hash, status, "
            "reverses_id, created_at) "
            "VALUES ('fh-orig', 't-root', 'a.py', 'edit', 1, X'61', 'h-a', 1, 'h-b', 'h-b', "
            "'applied', NULL, ?)",
            (now,),
        )
        await db.connection.execute(
            "INSERT INTO file_history "
            "(id, tool_execution_id, relative_path, action, before_exists, before_content, "
            "before_hash, expected_after_exists, expected_after_hash, after_hash, status, "
            "reverses_id, created_at) "
            "VALUES ('fh-res-fail', 't-child-1', 'a.py', 'restore', 1, X'62', 'h-b', 1, 'h-a', "
            "NULL, 'failed', 'fh-orig', ?)",
            (now,),
        )
        await db.connection.execute(
            "INSERT INTO tool_executions "
            "(id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
            "arguments_json, arguments_hash, status, created_at) "
            "VALUES ('t-res-1', ?, 'res-1', NULL, 'restore', '{}', 'h3', 'succeeded', ?)",
            (run.id, now),
        )
        await db.connection.execute(
            "INSERT INTO tool_executions "
            "(id, run_id, tool_call_id, parent_tool_execution_id, tool_name, "
            "arguments_json, arguments_hash, status, created_at) "
            "VALUES ('t-res-2', ?, 'res-2', NULL, 'restore', '{}', 'h4', 'succeeded', ?)",
            (run.id, now),
        )
        await db.connection.execute(
            "INSERT INTO file_history "
            "(id, tool_execution_id, relative_path, action, before_exists, before_content, "
            "before_hash, expected_after_exists, expected_after_hash, after_hash, status, "
            "reverses_id, created_at) "
            "VALUES ('fh-res-ok1', 't-res-1', 'a.py', 'restore', 1, X'62', 'h-b', 1, 'h-a', "
            "'h-a', 'applied', 'fh-orig', ?)",
            (now,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            await db.connection.execute(
                "INSERT INTO file_history "
                "(id, tool_execution_id, relative_path, action, before_exists, before_content, "
                "before_hash, expected_after_exists, expected_after_hash, after_hash, status, "
                "reverses_id, created_at) "
                "VALUES ('fh-res-ok2', 't-res-2', 'a.py', 'restore', 1, X'62', 'h-b', 1, 'h-a', "
                "'h-a', 'applied', 'fh-orig', ?)",
                (now,),
            )


def test_cross_process_workspace_reservation_and_resume_claim(tmp_path: Path) -> None:
    """Two separate OS processes cannot both reserve a workspace or claim the same run."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    cfg_hash = compute_config_hash({"model": "openai:gpt-4o-mini", "mode": "build"})

    async def _setup() -> tuple[str, str, str]:
        async with ApplicationDatabase(db_path) as db:
            svc = SessionService(db)
            ws = await svc.get_or_create_workspace(ws_path)
            sess = await svc.create_session(
                workspace_id=ws.id,
                title="Contention test",
                model="openai:gpt-4o-mini",
                mode="build",
            )
            run, claim = await svc.start_run(
                session_id=sess.id,
                workspace_id=ws.id,
                model="openai:gpt-4o-mini",
                mode="build",
                config_hash=cfg_hash,
            )
            # Mark waiting_approval and release claim so two processes race to claim it.
            await svc.transition_run(
                claim=claim,
                new_status="waiting_approval",
                release_claim=True,
            )
            return ws.id, sess.id, run.id

    ws_id, sess_id, run_id = asyncio.run(_setup())

    # Race 1: competing new run must be rejected while waiting_approval holds workspace.
    script_start = (
        "import asyncio\n"
        "from pathlib import Path\n"
        "from coding_agent.storage import ApplicationDatabase, SessionService, RunConflictError\n"
        "async def main():\n"
        f"    async with ApplicationDatabase(Path({str(db_path)!r})) as db:\n"
        "        svc = SessionService(db)\n"
        "        try:\n"
        f"            await svc.start_run(session_id={sess_id!r}, workspace_id={ws_id!r}, "
        f"model='openai:gpt-4o-mini', mode='build', config_hash={cfg_hash!r})\n"
        "            print('STARTED')\n"
        "        except RunConflictError:\n"
        "            print('CONFLICT')\n"
        "asyncio.run(main())\n"
    )
    res_start = subprocess.run(
        [sys.executable, "-c", script_start],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_start.stdout.strip() == "CONFLICT"

    # Race 2: two processes simultaneously claim the same waiting_approval run.
    script_claim = (
        "import asyncio\n"
        "from pathlib import Path\n"
        "from coding_agent.storage import ApplicationDatabase, SessionService, RunConflictError\n"
        "async def main():\n"
        f"    async with ApplicationDatabase(Path({str(db_path)!r})) as db:\n"
        "        svc = SessionService(db)\n"
        "        try:\n"
        f"            await svc.claim_run(run_id={run_id!r}, expected_config_hash={cfg_hash!r})\n"
        "            print('CLAIMED')\n"
        "        except RunConflictError:\n"
        "            print('REJECTED')\n"
        "asyncio.run(main())\n"
    )
    p1 = subprocess.Popen([sys.executable, "-c", script_claim], stdout=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([sys.executable, "-c", script_claim], stdout=subprocess.PIPE, text=True)
    out1, _ = p1.communicate(timeout=15)
    out2, _ = p2.communicate(timeout=15)
    assert p1.returncode == 0 and p2.returncode == 0
    outcomes = sorted([out1.strip(), out2.strip()])
    assert outcomes == ["CLAIMED", "REJECTED"]

    # Also verify config_hash mismatch and uncertain reservation hold.
    async def _check_uncertain() -> None:
        async with ApplicationDatabase(db_path) as db:
            svc = SessionService(db)
            with pytest.raises(RunConflictError, match="configuration hash mismatch"):
                await svc.claim_run(run_id=run_id, expected_config_hash="wrong-hash")

    asyncio.run(_check_uncertain())


@pytest.mark.asyncio
async def test_transaction_leaves_no_open_transaction_on_error(tmp_path: Path) -> None:
    """Ensure failing inside transaction() rolls back cleanly without leaking state."""
    async with ApplicationDatabase(tmp_path / "tx.sqlite3") as db:
        with pytest.raises(RuntimeError, match="boom"):
            async with db.transaction():
                await db.connection.execute(
                    "INSERT INTO workspaces (id, root_path, created_at) VALUES ('w1', 'p1', 't1')"
                )
                raise RuntimeError("boom")
        assert not db.connection.in_transaction
        cursor = await db.connection.execute("SELECT COUNT(*) FROM workspaces")
        row = await cursor.fetchone()
        assert row is not None and int(row[0]) == 0


@pytest.mark.asyncio
async def test_bug16_database_open_closes_on_migrate_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-16: Close SQLite connection if migration fails during open()."""
    db = ApplicationDatabase(tmp_path / "fail.sqlite3")

    async def _fail_migrate() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(db, "_migrate", _fail_migrate)
    with pytest.raises(RuntimeError, match="boom"):
        await db.open()
    assert db._conn is None
