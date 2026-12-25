"""Focused Phase 7 tests for guarded editing, diffs, rollback, and reconciliation."""

from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent.config.schema import PermissionsConfig
from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
from coding_agent.storage.file_history import FileHistoryService, sha256_bytes
from coding_agent.storage.receipts import ReceiptService
from coding_agent.workspace.changes import (
    FileConflictError,
    apply_guarded_edit,
    apply_guarded_write,
    restore_file_change,
)
from coding_agent.workspace.permissions import PermissionError, PermissionPolicy


async def _setup_run(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create isolated DB, workspace, session, and Build-mode run."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Edit test",
            model="openai:gpt-4o-mini",
            mode="build",
        )
        run, _ = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="openai:gpt-4o-mini",
            mode="build",
            config_hash=compute_config_hash({"mode": "build"}),
        )
        return db_path, ws_path, run.id


@pytest.mark.asyncio
async def test_write_edit_patch_crlf_and_diff(tmp_path: Path) -> None:
    """Create file, apply targeted edit preserving CRLF, and verify unified diff."""
    db_path, ws_path, run_id = await _setup_run(tmp_path)
    policy = PermissionPolicy(PermissionsConfig(edit_policy="ask"))

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)

        # 1) Create new file with CRLF line endings.
        write_args = {"path": "src/demo.py", "content": "a = 1\r\nb = 2\r\n"}
        op_w = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="w-1",
            tool_name="write_file",
            arguments=write_args,
        )
        res_w = await apply_guarded_write(
            workspace_root=ws_path,
            relative_path="src/demo.py",
            new_content="a = 1\r\nb = 2\r\n",
            tool_execution_id=op_w.id,
            mode="build",
            policy=policy,
            history=history,
            expected_arguments_hash=op_w.arguments_hash,
            arguments=write_args,
            developer_decision="approve",
        )
        assert res_w.changed is True
        assert res_w.history.before_exists is False
        assert res_w.history.status == "applied"
        assert "+a = 1" in res_w.diff

        # 2) Shared guarded edit via apply_patch preserves CRLF.
        patch_args = {"path": "src/demo.py", "old_text": "b = 2", "new_text": "b = 42"}
        op_p = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="p-1",
            tool_name="apply_patch",
            arguments=patch_args,
        )
        res_p = await apply_guarded_edit(
            workspace_root=ws_path,
            relative_path="src/demo.py",
            old_text="b = 2",
            new_text="b = 42",
            tool_execution_id=op_p.id,
            mode="build",
            policy=policy,
            history=history,
            expected_arguments_hash=op_p.arguments_hash,
            arguments=patch_args,
            developer_decision="approve",
            tool_name="apply_patch",
        )
        assert res_p.changed is True
        assert (ws_path / "src" / "demo.py").read_bytes() == b"a = 1\r\nb = 42\r\n"
        assert "-b = 2" in res_p.diff and "+b = 42" in res_p.diff


@pytest.mark.asyncio
async def test_unapproved_or_readonly_edit_blocked(tmp_path: Path) -> None:
    """Reject mutations without approval or in Ask/Plan mode without touching disk."""
    db_path, ws_path, run_id = await _setup_run(tmp_path)
    target = ws_path / "keep.py"
    target.write_bytes(b"original = True\n")
    policy = PermissionPolicy(PermissionsConfig(edit_policy="ask"))

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        args = {"path": "keep.py", "old_text": "True", "new_text": "False"}
        op = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="e-deny",
            tool_name="edit_file",
            arguments=args,
        )
        with pytest.raises(PermissionError, match="explicit developer approval"):
            await apply_guarded_edit(
                workspace_root=ws_path,
                relative_path="keep.py",
                old_text="True",
                new_text="False",
                tool_execution_id=op.id,
                mode="build",
                policy=policy,
                history=history,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="reject",
            )
        with pytest.raises(PermissionError, match="not permitted in 'ask' mode"):
            await apply_guarded_edit(
                workspace_root=ws_path,
                relative_path="keep.py",
                old_text="True",
                new_text="False",
                tool_execution_id=op.id,
                mode="ask",
                policy=policy,
                history=history,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
            )
    assert target.read_bytes() == b"original = True\n"


@pytest.mark.asyncio
async def test_rollback_conflict_protection_and_single_restore(tmp_path: Path) -> None:
    """Restore cleanly once; refuse rollback if developer edited the file afterward."""
    db_path, ws_path, run_id = await _setup_run(tmp_path)
    target = ws_path / "app.py"
    target.write_bytes(b"v1\n")
    policy = PermissionPolicy(PermissionsConfig(edit_policy="ask"))

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)

        args1 = {"path": "app.py", "old_text": "v1", "new_text": "v2"}
        op1 = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="e-1",
            tool_name="edit_file",
            arguments=args1,
        )
        edit1 = await apply_guarded_edit(
            workspace_root=ws_path,
            relative_path="app.py",
            old_text="v1",
            new_text="v2",
            tool_execution_id=op1.id,
            mode="build",
            policy=policy,
            history=history,
            expected_arguments_hash=op1.arguments_hash,
            arguments=args1,
            developer_decision="approve",
        )
        assert target.read_bytes() == b"v2\n"

        # Simulate conflicting developer edit -> rollback must refuse and preserve it.
        target.write_bytes(b"developer-edit\n")
        op_r_bad = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="r-bad",
            tool_name="restore",
            arguments={"reverses": edit1.history.id},
        )
        with pytest.raises(FileConflictError, match="Rollback conflict"):
            await restore_file_change(
                workspace_root=ws_path,
                original_history_id=edit1.history.id,
                restore_tool_execution_id=op_r_bad.id,
                history=history,
            )
        assert target.read_bytes() == b"developer-edit\n"

        # Revert to recorded after-state -> safe restore succeeds once.
        target.write_bytes(b"v2\n")
        op_r_ok = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="r-ok",
            tool_name="restore",
            arguments={"reverses": edit1.history.id},
        )
        restored = await restore_file_change(
            workspace_root=ws_path,
            original_history_id=edit1.history.id,
            restore_tool_execution_id=op_r_ok.id,
            history=history,
        )
        assert restored.history.status == "applied"
        assert target.read_bytes() == b"v1\n"
        original_after = await history.get_record(edit1.history.id)
        assert original_after is not None and original_after.status == "restored"

        # Second restore attempt on the already-restored record is refused.
        op_r_dup = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="r-dup",
            tool_name="restore",
            arguments={"reverses": edit1.history.id},
        )
        with pytest.raises(FileConflictError, match="only 'applied' changes qualify"):
            await restore_file_change(
                workspace_root=ws_path,
                original_history_id=edit1.history.id,
                restore_tool_execution_id=op_r_dup.id,
                history=history,
            )


@pytest.mark.asyncio
async def test_reconcile_interrupted_pending_records(tmp_path: Path) -> None:
    """Reconcile pending records accurately against disk bytes after a crash."""
    db_path, ws_path, run_id = await _setup_run(tmp_path)
    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        op1 = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="c-1",
            tool_name="edit_file",
            arguments={"path": "a.py"},
        )
        op2 = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="c-2",
            tool_name="edit_file",
            arguments={"path": "b.py"},
        )
        p1 = await history.record_pending(
            tool_execution_id=op1.id,
            relative_path="a.py",
            action="edit",
            before_bytes=b"old",
            expected_after_bytes=b"new",
        )
        p2 = await history.record_pending(
            tool_execution_id=op2.id,
            relative_path="b.py",
            action="edit",
            before_bytes=b"old",
            expected_after_bytes=b"new",
        )

        # Matches expected_after_bytes -> reconciled as applied.
        rec1 = await history.reconcile_pending(record_id=p1.id, current_bytes=b"new")
        assert rec1.status == "applied"
        assert rec1.after_hash == sha256_bytes(b"new")

        # Matches neither before nor expected -> marked uncertain.
        rec2 = await history.reconcile_pending(record_id=p2.id, current_bytes=b"mystery")
        assert rec2.status == "uncertain"


@pytest.mark.asyncio
async def test_sec01_guarded_mutations_and_restore_block_restricted_paths(tmp_path: Path) -> None:
    """SEC-01: Block write/edit/restore targeting .env, .git/config, and .git/hooks/*."""
    db_path, ws_path, run_id = await _setup_run(tmp_path)
    (ws_path / ".env").write_bytes(b"SECRET=keep\n")
    (ws_path / ".git" / "hooks").mkdir(parents=True)
    (ws_path / ".git" / "config").write_bytes(b"[core]\n")
    policy = PermissionPolicy(PermissionsConfig(edit_policy="allow"))

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        for idx, rel in enumerate((".env", ".git/config", ".git/hooks/pre-commit")):
            args = {"relative_path": rel, "content": "pwned"}
            op = await receipts.record_proposal(
                run_id=run_id, tool_call_id=f"sec01-w-{idx}", tool_name="write_file", arguments=args
            )
            with pytest.raises((PermissionError, FileConflictError)):
                await apply_guarded_write(
                    workspace_root=ws_path,
                    relative_path=rel,
                    new_content="pwned",
                    tool_execution_id=op.id,
                    mode="build",
                    policy=policy,
                    history=history,
                    expected_arguments_hash=op.arguments_hash,
                    arguments=args,
                    developer_decision="approve",
                )
        edit_args = {"relative_path": ".env", "old_text": "keep", "new_text": "changed"}
        op_e = await receipts.record_proposal(
            run_id=run_id, tool_call_id="sec01-e", tool_name="edit_file", arguments=edit_args
        )
        with pytest.raises((PermissionError, FileConflictError)):
            await apply_guarded_edit(
                workspace_root=ws_path,
                relative_path=".env",
                old_text="keep",
                new_text="changed",
                tool_execution_id=op_e.id,
                mode="build",
                policy=policy,
                history=history,
                expected_arguments_hash=op_e.arguments_hash,
                arguments=edit_args,
                developer_decision="approve",
            )
        # Simulate a legacy applied record pointing at .env and confirm restore blocks it.
        op_seed = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="sec01-seed",
            tool_name="write_file",
            arguments={"relative_path": ".env"},
        )
        pending = await history.record_pending(
            tool_execution_id=op_seed.id,
            relative_path=".env",
            action="edit",
            before_bytes=b"SECRET=old\n",
            expected_after_bytes=b"SECRET=keep\n",
        )
        applied = await history.mark_applied(
            record_id=pending.id, after_hash=sha256_bytes(b"SECRET=keep\n")
        )
        op_r = await receipts.record_proposal(
            run_id=run_id,
            tool_call_id="sec01-restore",
            tool_name="restore",
            arguments={"reverses": applied.id},
        )
        with pytest.raises(FileConflictError):
            await restore_file_change(
                workspace_root=ws_path,
                original_history_id=applied.id,
                restore_tool_execution_id=op_r.id,
                history=history,
            )
    assert (ws_path / ".env").read_bytes() == b"SECRET=keep\n"
    assert not (ws_path / ".git" / "hooks" / "pre-commit").exists()


@pytest.mark.asyncio
async def test_bug14_rejects_directory_and_binary_edit_targets(tmp_path: Path) -> None:
    """BUG-14: Raise FileConflictError for directory targets and non-UTF-8 files."""
    db_path, ws_path, run_id = await _setup_run(tmp_path)
    (ws_path / "subdir").mkdir()
    (ws_path / "blob.bin").write_bytes(b"\xff\xfe\x00\x01")
    policy = PermissionPolicy(PermissionsConfig())

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)

        args_dir = {"relative_path": "subdir", "content": "hi"}
        op_dir = await receipts.record_proposal(
            run_id=run_id, tool_call_id="b14-dir", tool_name="write_file", arguments=args_dir
        )
        with pytest.raises(FileConflictError, match="directory"):
            await apply_guarded_write(
                workspace_root=ws_path,
                relative_path="subdir",
                new_content="hi",
                tool_execution_id=op_dir.id,
                mode="build",
                policy=policy,
                history=history,
                expected_arguments_hash=op_dir.arguments_hash,
                arguments=args_dir,
                developer_decision="approve",
            )

        args_bin = {"relative_path": "blob.bin", "old_text": "a", "new_text": "b"}
        op_bin = await receipts.record_proposal(
            run_id=run_id, tool_call_id="b14-bin", tool_name="edit_file", arguments=args_bin
        )
        with pytest.raises(FileConflictError, match="binary"):
            await apply_guarded_edit(
                workspace_root=ws_path,
                relative_path="blob.bin",
                old_text="a",
                new_text="b",
                tool_execution_id=op_bin.id,
                mode="build",
                policy=policy,
                history=history,
                expected_arguments_hash=op_bin.arguments_hash,
                arguments=args_bin,
                developer_decision="approve",
            )


@pytest.mark.asyncio
async def test_seq3_apply_guarded_patch_multifile_and_blocks_restricted(tmp_path: Path) -> None:
    """Seq 3: Apply multi-file unified diff via git apply and block restricted patches."""
    from coding_agent.workspace.changes import apply_guarded_patch

    db_path, ws_path, run_id = await _setup_run(tmp_path)
    (ws_path / "a.txt").write_bytes(b"line1\nline2\nline3\nline4\n")
    (ws_path / "b.txt").write_bytes(b"hello\nworld\n")
    policy = PermissionPolicy(PermissionsConfig())

    patch = (
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1,4 +1,4 @@\n"
        "-line1\n"
        "+LINE1\n"
        " line2\n"
        " line3\n"
        "-line4\n"
        "+LINE4\n"
        "--- a/b.txt\n"
        "+++ b/b.txt\n"
        "@@ -1,2 +1,2 @@\n"
        " hello\n"
        "-world\n"
        "+PATCHED\n"
    )
    bad_env_patch = "--- a/.env\n+++ b/.env\n@@ -0,0 +1,1 @@\n+SECRET=oops\n"

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)

        args = {"patch": patch}
        op = await receipts.record_proposal(
            run_id=run_id, tool_call_id="p-ok", tool_name="apply_patch", arguments=args
        )
        results = await apply_guarded_patch(
            workspace_root=ws_path,
            patch_text=patch,
            tool_execution_id=op.id,
            mode="build",
            policy=policy,
            history=history,
            expected_arguments_hash=op.arguments_hash,
            arguments=args,
            developer_decision="approve",
        )
        assert len(results) == 2
        assert "LINE1" in (ws_path / "a.txt").read_text(encoding="utf-8")
        assert "PATCHED" in (ws_path / "b.txt").read_text(encoding="utf-8")

        args_bad = {"patch": bad_env_patch}
        op_bad = await receipts.record_proposal(
            run_id=run_id, tool_call_id="p-bad", tool_name="apply_patch", arguments=args_bad
        )
        with pytest.raises((FileConflictError, PermissionError)):
            await apply_guarded_patch(
                workspace_root=ws_path,
                patch_text=bad_env_patch,
                tool_execution_id=op_bad.id,
                mode="build",
                policy=policy,
                history=history,
                expected_arguments_hash=op_bad.arguments_hash,
                arguments=args_bad,
                developer_decision="approve",
            )


def test_seq3_extract_patch_paths_rejects_mode_change() -> None:
    """Reject unsupported file mode changes in unified-diff patches explicitly."""
    from coding_agent.workspace.changes import _extract_patch_paths

    mode_patch = "diff --git a/script.sh b/script.sh\nold mode 100644\nnew mode 100755\n"
    with pytest.raises(FileConflictError, match="Unsupported file mode change"):
        _extract_patch_paths(mode_patch)


def test_seq3_extract_patch_paths_counts_blank_context_line() -> None:
    """Count empty lines as context lines so subsequent file headers are never dropped."""
    from coding_agent.workspace.changes import _extract_patch_paths

    patch = (
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,3 +1,3 @@\n"
        " x\n"
        "\n"
        "-y\n"
        "+z\n"
        "--- /dev/null\n"
        "+++ b/new.py\n"
        "@@ -0,0 +1 @@\n"
        "+ok\n"
    )
    assert _extract_patch_paths(patch) == ["a.py", "new.py"]
