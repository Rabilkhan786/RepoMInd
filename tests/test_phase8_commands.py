"""Focused Phase 8 tests for controlled command execution and verification."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from coding_agent.config.schema import PermissionsConfig
from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
from coding_agent.storage.file_history import FileHistoryService
from coding_agent.storage.receipts import ReceiptService
from coding_agent.workspace.changes import apply_guarded_edit
from coding_agent.workspace.permissions import PermissionError, PermissionPolicy
from coding_agent.workspace.tools.commands import CommandExecutionError, run_controlled_command


async def _setup_build_run(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create isolated DB, workspace, session, and Build-mode run."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Command test",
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
async def test_reproduce_fix_and_verify_bug_loop(tmp_path: Path) -> None:
    """Reproduce failing fixture test, apply Phase 7 fix, and verify exit_code 0."""
    db_path, ws_path, run_id = await _setup_build_run(tmp_path)
    (ws_path / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    (ws_path / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    policy = PermissionPolicy(
        PermissionsConfig(edit_policy="ask", command_policy="ask", allow_trusted_host_commands=True)
    )
    cmd = [sys.executable, "-B", "-m", "pytest", "-q", "test_calc.py"]

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)

        # 1) Reproduce failure.
        args_run1 = {"cmd": cmd, "cwd": "."}
        op1 = await receipts.record_proposal(
            run_id=run_id, tool_call_id="run-1", tool_name="run_command", arguments=args_run1
        )
        res1 = await run_controlled_command(
            workspace_root=ws_path,
            command=cmd,
            tool_execution_id=op1.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op1.arguments_hash,
            arguments=args_run1,
            developer_decision="approve",
        )
        assert res1.status == "failed"
        assert res1.exit_code != 0

        # 2) Apply authorized edit.
        edit_args = {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"}
        op_edit = await receipts.record_proposal(
            run_id=run_id, tool_call_id="edit-1", tool_name="edit_file", arguments=edit_args
        )
        await apply_guarded_edit(
            workspace_root=ws_path,
            relative_path="calc.py",
            old_text="return a - b",
            new_text="return a + b",
            tool_execution_id=op_edit.id,
            mode="build",
            policy=policy,
            history=history,
            expected_arguments_hash=op_edit.arguments_hash,
            arguments=edit_args,
            developer_decision="approve",
        )

        # 3) Re-run verification test -> real exit_code 0.
        args_run2 = {"cmd": cmd, "cwd": "."}
        op2 = await receipts.record_proposal(
            run_id=run_id, tool_call_id="run-2", tool_name="run_command", arguments=args_run2
        )
        res2 = await run_controlled_command(
            workspace_root=ws_path,
            command=cmd,
            tool_execution_id=op2.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op2.arguments_hash,
            arguments=args_run2,
            developer_decision="approve",
        )
        assert res2.status == "succeeded"
        assert res2.exit_code == 0


@pytest.mark.asyncio
async def test_unsafe_disallowed_and_missing_isolation_fail_closed(tmp_path: Path) -> None:
    """Block Ask mode, shells, disallowed executables, and missing isolation."""
    db_path, ws_path, run_id = await _setup_build_run(tmp_path)
    no_host_policy = PermissionPolicy(
        PermissionsConfig(command_policy="ask", allow_trusted_host_commands=False)
    )
    host_policy = PermissionPolicy(
        PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
    )

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        args = {"cmd": [sys.executable, "-c", "print(1)"]}
        op = await receipts.record_proposal(
            run_id=run_id, tool_call_id="iso-1", tool_name="run_command", arguments=args
        )

        # Fail closed when isolation unavailable and trusted host disabled.
        with pytest.raises(CommandExecutionError, match="failing closed"):
            await run_controlled_command(
                workspace_root=ws_path,
                command=[sys.executable, "-c", "print(1)"],
                tool_execution_id=op.id,
                mode="build",
                policy=no_host_policy,
                receipts=receipts,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
                isolation_available=False,
            )

        # Disallow Ask mode execution.
        with pytest.raises(PermissionError, match="not permitted in 'ask' mode"):
            await run_controlled_command(
                workspace_root=ws_path,
                command=[sys.executable, "-c", "print(1)"],
                tool_execution_id=op.id,
                mode="ask",
                policy=host_policy,
                receipts=receipts,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
            )

        # Disallow shell executables.
        with pytest.raises(CommandExecutionError, match="Shell executable"):
            await run_controlled_command(
                workspace_root=ws_path,
                command=["cmd", "/c", "echo hi"],
                tool_execution_id=op.id,
                mode="build",
                policy=host_policy,
                receipts=receipts,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
            )

        # Disallow traversal cwd.
        with pytest.raises(CommandExecutionError, match="traversal denied"):
            await run_controlled_command(
                workspace_root=ws_path,
                command=[sys.executable, "-c", "print(1)"],
                relative_cwd="..",
                tool_execution_id=op.id,
                mode="build",
                policy=host_policy,
                receipts=receipts,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
            )


@pytest.mark.asyncio
async def test_timeout_records_uncertain_and_blocks_blind_retry(tmp_path: Path) -> None:
    """Timeout marks receipt uncertain and refuses blind replay on the same op ID."""
    db_path, ws_path, run_id = await _setup_build_run(tmp_path)
    policy = PermissionPolicy(
        PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
    )
    cmd = [sys.executable, "-c", "import time; time.sleep(5)"]

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        args = {"cmd": cmd}
        op = await receipts.record_proposal(
            run_id=run_id, tool_call_id="to-1", tool_name="run_command", arguments=args
        )
        res = await run_controlled_command(
            workspace_root=ws_path,
            command=cmd,
            tool_execution_id=op.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op.arguments_hash,
            arguments=args,
            developer_decision="approve",
            timeout_seconds=1,
        )
        assert res.status == "uncertain"
        assert res.exit_code is None

        reloaded = await receipts.get_root_tool(run_id=run_id, tool_call_id="to-1")
        assert reloaded is not None and reloaded.status == "uncertain"

        # Refuses blind retry on the uncertain operation ID.
        with pytest.raises(CommandExecutionError, match="refusing blind retry"):
            await run_controlled_command(
                workspace_root=ws_path,
                command=cmd,
                tool_execution_id=op.id,
                mode="build",
                policy=policy,
                receipts=receipts,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
                timeout_seconds=1,
            )


@pytest.mark.asyncio
async def test_output_truncation_is_bounded(tmp_path: Path) -> None:
    """Truncate large stdout accurately and record truncated=True."""
    db_path, ws_path, run_id = await _setup_build_run(tmp_path)
    policy = PermissionPolicy(
        PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
    )
    cmd = [sys.executable, "-c", "print('X' * 500)"]

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        args = {"cmd": cmd}
        op = await receipts.record_proposal(
            run_id=run_id, tool_call_id="trunc-1", tool_name="run_command", arguments=args
        )
        res = await run_controlled_command(
            workspace_root=ws_path,
            command=cmd,
            tool_execution_id=op.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op.arguments_hash,
            arguments=args,
            developer_decision="approve",
            max_output_chars=100,
        )
        assert res.status == "succeeded"
        assert res.truncated is True
        assert len(res.stdout) == 100


@pytest.mark.asyncio
async def test_sec04_executable_path_bypass_blocked(tmp_path: Path) -> None:
    """SEC-04: Reject arbitrary path executables masquerading as allowlisted tool names."""
    db_path, ws_path, run_id = await _setup_build_run(tmp_path)
    fake_bin = ws_path / "scripts" / "pytest.exe"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_bytes(b"not-a-real-pytest")
    host_policy = PermissionPolicy(
        PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
    )

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        for idx, cmd in enumerate(
            (
                ["./scripts/pytest.exe"],
                [str(fake_bin)],
                ["/tmp/evil/git"],
            )
        ):
            args = {"cmd": cmd}
            op = await receipts.record_proposal(
                run_id=run_id, tool_call_id=f"sec04-{idx}", tool_name="run_command", arguments=args
            )
            with pytest.raises(CommandExecutionError):
                await run_controlled_command(
                    workspace_root=ws_path,
                    command=cmd,
                    tool_execution_id=op.id,
                    mode="build",
                    policy=host_policy,
                    receipts=receipts,
                    expected_arguments_hash=op.arguments_hash,
                    arguments=args,
                    developer_decision="approve",
                )


@pytest.mark.asyncio
async def test_sec06_command_output_redacts_secrets(tmp_path: Path) -> None:
    """SEC-06: Redact secret-like tokens from command stdout/stderr and tool_executions."""
    db_path, ws_path, run_id = await _setup_build_run(tmp_path)
    synthetic = "gsk_syntheticSecretToken1234567890"
    host_policy = PermissionPolicy(
        PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
    )
    cmd = [sys.executable, "-c", f"print('leak={synthetic}')"]

    async with ApplicationDatabase(db_path) as db:
        receipts = ReceiptService(db)
        args = {"cmd": cmd}
        op = await receipts.record_proposal(
            run_id=run_id, tool_call_id="sec06-out", tool_name="run_command", arguments=args
        )
        res = await run_controlled_command(
            workspace_root=ws_path,
            command=cmd,
            tool_execution_id=op.id,
            mode="build",
            policy=host_policy,
            receipts=receipts,
            expected_arguments_hash=op.arguments_hash,
            arguments=args,
            developer_decision="approve",
        )
        assert synthetic not in res.stdout
        assert "[REDACTED]" in res.stdout
        stored = await receipts.get_root_tool(run_id=run_id, tool_call_id="sec06-out")
        assert stored is not None and synthetic not in (stored.result_json or "")


def test_sec06_docker_staging_excludes_restricted_files(tmp_path: Path) -> None:
    """SEC-06: Staging directory omits .env, .git/config, and *.key while keeping code."""
    from coding_agent.config.schema import DEFAULT_DENY_GLOBS
    from coding_agent.workspace.permissions import DEFAULT_IGNORED_DIRS
    from coding_agent.workspace.tools.commands import _stage_sanitized_workspace

    ws = tmp_path / "repo"
    (ws / "src").mkdir(parents=True)
    (ws / ".git").mkdir()
    (ws / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=never-mount\n", encoding="utf-8")
    (ws / "private.key").write_text("KEY=never-mount\n", encoding="utf-8")
    (ws / ".git" / "config").write_text("[core]\n", encoding="utf-8")

    staging = _stage_sanitized_workspace(
        ws.resolve(strict=True),
        deny_globs=DEFAULT_DENY_GLOBS,
        ignored_dirs=DEFAULT_IGNORED_DIRS,
    )
    try:
        stage_root = Path(staging.name)
        assert (stage_root / "src" / "app.py").is_file()
        assert not (stage_root / ".env").exists()
        assert not (stage_root / "private.key").exists()
        assert not (stage_root / ".git").exists()
    finally:
        staging.cleanup()


def test_sec06_docker_staging_preserves_empty_dirs_and_wraps_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U3/F3: Preserve empty allowed dirs and wrap copy OSError as CommandExecutionError."""
    import shutil

    from coding_agent.workspace.permissions import DEFAULT_DENY_GLOBS, DEFAULT_IGNORED_DIRS
    from coding_agent.workspace.tools.commands import _stage_sanitized_workspace

    ws = tmp_path / "ws"
    (ws / "empty_dir").mkdir(parents=True)
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")

    staging = _stage_sanitized_workspace(
        ws.resolve(),
        deny_globs=DEFAULT_DENY_GLOBS,
        ignored_dirs=DEFAULT_IGNORED_DIRS,
    )
    try:
        assert (Path(staging.name) / "empty_dir").is_dir()
        assert (Path(staging.name) / "app.py").is_file()
    finally:
        staging.cleanup()

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("unreadable file")

    monkeypatch.setattr(shutil, "copy2", _boom)
    with pytest.raises(CommandExecutionError, match="Failed to stage sanitized workspace"):
        _stage_sanitized_workspace(
            ws.resolve(),
            deny_globs=DEFAULT_DENY_GLOBS,
            ignored_dirs=DEFAULT_IGNORED_DIRS,
        )


@pytest.mark.asyncio
async def test_bug05_missing_cwd_raises_command_execution_error(tmp_path: Path) -> None:
    """BUG-05: Missing relative_cwd raises CommandExecutionError instead of FileNotFoundError."""
    from coding_agent.workspace.tools.commands import _validate_cwd

    with pytest.raises(CommandExecutionError, match="does not exist"):
        _validate_cwd(tmp_path, "does-not-exist")


@pytest.mark.asyncio
async def test_bug12_timeout_kills_process_tree_and_preserves_partial_output(
    tmp_path: Path,
) -> None:
    """BUG-12: Kill subprocess tree on timeout and return partial stdout already emitted."""
    from coding_agent.workspace.tools.commands import _run_bounded_async_subprocess

    cmd = (
        sys.executable,
        "-u",
        "-c",
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "print(f'CHILD={p.pid}', flush=True); "
        "time.sleep(30)",
    )
    exit_code, stdout, _stderr, _trunc, timed_out = await _run_bounded_async_subprocess(
        cmd,
        cwd=tmp_path,
        timeout_seconds=1,
        max_output_chars=500,
    )
    assert timed_out is True
    assert exit_code is None
    assert "CHILD=" in stdout
    child_pid = int(stdout.split("CHILD=", 1)[1].splitlines()[0].strip())

    def _pid_alive(pid: int) -> bool:
        if sys.platform == "win32":
            import subprocess

            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                check=False,
            )
            return str(pid) in res.stdout
        import os

        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    try:
        assert not _pid_alive(child_pid), f"Grandchild PID {child_pid} survived timeout."
    finally:
        if _pid_alive(child_pid):
            import contextlib
            import os
            import signal

            with contextlib.suppress(OSError):
                os.kill(child_pid, signal.SIGTERM)


def test_annotate_docker_env_limitation_flags_missing_gui_libs() -> None:
    """Flag headless Docker GUI library failures without altering normal stderr."""
    from coding_agent.workspace.tools.commands import _annotate_docker_env_limitation

    tk_err = "ImportError: libtk8.6.so: cannot open shared object file"
    out = _annotate_docker_env_limitation(tk_err, image="python:3.12-alpine")
    assert "[env: headless Docker image 'python:3.12-alpine'" in out
    assert _annotate_docker_env_limitation("ValueError: bad input", image="python:3.12-alpine") == (
        "ValueError: bad input"
    )


def test_detect_execution_environment_docker_and_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report Docker-default headless tools and trusted-host allowlisted tools accurately."""
    import coding_agent.workspace.tools.commands as cmd_mod
    from coding_agent.workspace.tools.commands import detect_execution_environment

    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: True)
    docker_env = detect_execution_environment(tmp_path, PermissionsConfig())
    assert docker_env.backend == "docker"
    assert docker_env.available_executables == ("python", "python3")
    assert docker_env.gui_status == "unavailable"

    host_env = detect_execution_environment(
        tmp_path, PermissionsConfig(allow_trusted_host_commands=True)
    )
    assert host_env.backend == "trusted_host"
    assert "python" in host_env.available_executables
    assert host_env.gui_status in {"unavailable", "library_present_unverified"}

    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: False)
    unavail_env = detect_execution_environment(tmp_path, PermissionsConfig())
    assert unavail_env.backend == "unavailable"
    assert unavail_env.available_executables == ()
    assert unavail_env.gui_status == "unavailable"
