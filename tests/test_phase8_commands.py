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


def test_unavailable_command_error_helper_and_env_limited_flag(tmp_path: Path) -> None:
    """Ensure unavailable backend/executable errors and env_limited flag are structured."""
    from coding_agent.workspace.tools.commands import (
        CommandResult,
        _annotate_docker_env_limitation,
        _is_docker_env_limited,
        _is_unavailable_command_error,
    )

    assert _is_unavailable_command_error(
        "Command isolation is unavailable and trusted host execution is disabled; failing closed."
    )
    assert _is_unavailable_command_error(
        "Docker isolation is unavailable; failing closed without host execution."
    )
    assert _is_unavailable_command_error(
        "Executable 'pytest' is not installed in default Docker image 'python:3.12-alpine'."
    )
    assert _is_unavailable_command_error("Trusted executable not found on PATH: 'ruff'.")
    assert not _is_unavailable_command_error("Executable path '/bin/sh' is disallowed.")

    raw_err = "ImportError: libtk8.6.so: cannot open shared object file"
    annotated = _annotate_docker_env_limitation(raw_err, image="python:3.12-alpine")
    res = CommandResult(
        command=("python", "app.py"),
        cwd=tmp_path,
        status="failed",
        exit_code=1,
        stdout="",
        stderr=annotated,
        truncated=False,
        env_limited=annotated != raw_err,
    )
    assert res.env_limited is True
    pre_annotated = raw_err + "\n[env: already annotated]"
    assert _is_docker_env_limited(pre_annotated) is True
    assert (
        _annotate_docker_env_limitation(pre_annotated, image="python:3.12-alpine") == pre_annotated
    )


def test_phase4_truncate_preserves_head_and_tail() -> None:
    """Phase 4: Large command output keeps head, marker, and final summary/error."""
    from coding_agent.workspace.tools.commands import DEFAULT_MAX_OUTPUT_CHARS, _truncate

    assert DEFAULT_MAX_OUTPUT_CHARS == 8_000
    body = "HEADER_START\n" + ("noise_" * 3000) + "\nFINAL_PYTEST_SUMMARY"
    out, truncated = _truncate(body, DEFAULT_MAX_OUTPUT_CHARS)
    assert truncated is True
    assert out.startswith("HEADER_START")
    assert out.endswith("FINAL_PYTEST_SUMMARY")
    assert "[truncated " in out
    assert len(out) <= DEFAULT_MAX_OUTPUT_CHARS + 32


@pytest.mark.asyncio
async def test_phase4_drain_stream_bounded_preserves_true_tail() -> None:
    """Ensure streaming capture keeps final summary even past max_bytes."""
    import asyncio

    from coding_agent.workspace.tools.commands import _drain_stream_bounded

    reader = asyncio.StreamReader()
    reader.feed_data(b"HEAD_MARKER\n" + (b"X" * 40_000) + b"\nFINAL_SUMMARY")
    reader.feed_eof()
    text, overflow = await _drain_stream_bounded(reader, max_bytes=4_000)
    assert overflow is True
    assert text.startswith("HEAD_MARKER")
    assert text.endswith("FINAL_SUMMARY")


def test_option_a_global_config_allowlist_and_escalation_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Option A: Global config expands allowlist/image; project config cannot escalate."""
    import coding_agent.workspace.tools.commands as cmd_mod
    from coding_agent.config.schema import DEFAULT_ALLOWED_EXECUTABLES, DEFAULT_DOCKER_IMAGE
    from coding_agent.config.settings import ConfigError, load_config
    from coding_agent.workspace.tools.commands import (
        _effective_allowed_executables,
        _resolve_trusted_command_prefix,
        _validate_command_array,
        detect_execution_environment,
    )

    ws = tmp_path / "repo"
    (ws / ".coding-agent").mkdir(parents=True)
    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(
        "[permissions]\n"
        'allowed_executables = ["python", "node", "npm", "tsc", "powershell"]\n'
        'docker_image = "node:22-alpine"\n',
        encoding="utf-8",
    )

    # 1. Default config preserves original allowlist and image.
    default_perms = PermissionsConfig()
    assert default_perms.allowed_executables == DEFAULT_ALLOWED_EXECUTABLES
    assert default_perms.docker_image == DEFAULT_DOCKER_IMAGE

    # 2. Global config expands allowlist (while still stripping shells).
    loaded = load_config(workspace=ws, global_config_path=global_cfg)
    assert loaded.permissions.docker_image == "node:22-alpine"
    eff = _effective_allowed_executables(loaded.permissions)
    assert {"python", "node", "npm", "tsc"}.issubset(eff)
    assert "powershell" not in eff
    assert _validate_command_array(["node", "--version"], allowed_executables=eff) == (
        "node",
        "--version",
    )
    with pytest.raises(CommandExecutionError, match="Shell executable"):
        _validate_command_array(["powershell", "-c", "echo hi"], allowed_executables=eff)

    # 3. Custom Docker image does not claim unprobed executables are available.
    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: True)
    custom_env = detect_execution_environment(ws, loaded.permissions)
    assert custom_env.backend == "docker"
    assert custom_env.image == "node:22-alpine"
    assert custom_env.available_executables == ()

    # 4. Project config cannot expand allowed_executables or swap docker_image.
    proj_cfg = ws / ".coding-agent" / "config.toml"
    proj_cfg.write_text('[permissions]\nallowed_executables = ["cargo"]\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot expand global permissions.allowed_executables"):
        load_config(workspace=ws, global_config_path=global_cfg)

    proj_cfg.write_text('[permissions]\ndocker_image = "evil:latest"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot override global permissions.docker_image"):
        load_config(workspace=ws, global_config_path=global_cfg)

    # 5. Unverified Windows .cmd wrapper is refused without shell execution.
    fake_cmd = tmp_path / "unverified.cmd"
    fake_cmd.write_text("@echo off\r\n", encoding="utf-8")
    monkeypatch.setattr(cmd_mod, "_resolve_trusted_executable", lambda _exe, _ws: str(fake_cmd))
    with pytest.raises(CommandExecutionError, match="no verified native entrypoint"):
        _resolve_trusted_command_prefix("unverified", ws)


@pytest.mark.asyncio
async def test_dynamic_language_independent_policy_and_execution(tmp_path: Path) -> None:
    """Dynamic discovery finds tools without config; non-allowlisted always asks; shells denied."""
    import shutil

    from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.permissions import PermissionPolicy
    from coding_agent.workspace.tools.commands import (
        detect_execution_environment,
        run_controlled_command,
    )

    ws = tmp_path / "ws"
    ws.mkdir()

    # Default allowlist does NOT contain node, yet policy forces "ask" instead of auto-allow.
    perms = PermissionsConfig(command_policy="allow", allow_trusted_host_commands=True)
    policy = PermissionPolicy(perms)
    ev_node = policy.evaluate(
        mode="build",
        tool_name="run_command",
        arguments={"command": ["node", "--version"], "relative_cwd": "."},
    )
    assert ev_node.decision == "ask"
    assert "explicit developer approval" in ev_node.reason

    # Shells are hard-denied even when command_policy is "allow".
    for sh in ("bash", "sh", "cmd", "powershell", "pwsh", "env", "xargs", "sudo", "nohup"):
        ev_sh = policy.evaluate(
            mode="build",
            tool_name="run_command",
            arguments={"command": [sh, "-c", "echo hi"], "relative_cwd": "."},
        )
        assert ev_sh.decision == "deny"

    # Dynamic discovery reports installed non-Python tools without manual config.
    if shutil.which("node") is not None:
        env = detect_execution_environment(ws, perms)
        assert env.backend == "trusted_host"
        assert "node" in env.available_executables

        # Approved non-allowlisted executable executes cleanly; unapproved is denied.
        async with ApplicationDatabase(tmp_path / "app.sqlite3") as db:
            sessions = SessionService(db)
            ws_rec = await sessions.get_or_create_workspace(ws)
            sess = await sessions.create_session(
                workspace_id=ws_rec.id, model="test:m", mode="build", title="dyn"
            )
            run, _ = await sessions.start_run(
                session_id=sess.id,
                workspace_id=ws_rec.id,
                model="test:m",
                mode="build",
                config_hash=compute_config_hash({"mode": "build"}),
            )
            receipts = ReceiptService(db)
            args: dict[str, object] = {
                "command": ["node", "-e", "console.log('DYN_NODE_OK')"],
                "relative_cwd": ".",
            }
            op_unapproved = await receipts.record_proposal(
                run_id=run.id, tool_call_id="dyn-deny", tool_name="run_command", arguments=args
            )
            with pytest.raises(Exception, match="explicit developer approval"):
                await run_controlled_command(
                    workspace_root=ws,
                    command=["node", "-e", "console.log('DYN_NODE_OK')"],
                    relative_cwd=".",
                    tool_execution_id=op_unapproved.id,
                    mode="build",
                    policy=policy,
                    receipts=receipts,
                    expected_arguments_hash=op_unapproved.arguments_hash,
                    arguments=args,
                    developer_decision=None,
                )

            op_ok = await receipts.record_proposal(
                run_id=run.id, tool_call_id="dyn-ok", tool_name="run_command", arguments=args
            )
            await receipts.record_decision(
                tool_execution_id=op_ok.id,
                arguments_hash=op_ok.arguments_hash,
                decision="approve",
                decision_source="developer",
            )
            res = await run_controlled_command(
                workspace_root=ws,
                command=["node", "-e", "console.log('DYN_NODE_OK')"],
                relative_cwd=".",
                tool_execution_id=op_ok.id,
                mode="build",
                policy=policy,
                receipts=receipts,
                expected_arguments_hash=op_ok.arguments_hash,
                arguments=args,
                developer_decision="approve",
            )
            assert res.status == "succeeded"
            assert res.exit_code == 0
            assert "DYN_NODE_OK" in res.stdout


@pytest.mark.asyncio
async def test_phase3_read_tool_output_persistence_and_isolation(tmp_path: Path) -> None:
    """Phase 3: Persist redacted 200KB output in SQLite with session/workspace isolation."""
    from types import SimpleNamespace

    from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.permissions import PermissionPolicy
    from coding_agent.workspace.tools.commands import (
        build_read_tool_output_tool,
        run_controlled_command,
    )

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    perms = PermissionsConfig(command_policy="allow", allow_trusted_host_commands=True)
    policy = PermissionPolicy(perms)
    synth_secret = "sk-1234567890abcdefghijklmnop"

    async with ApplicationDatabase(tmp_path / "app.sqlite3") as db:
        sessions = SessionService(db)
        w1 = await sessions.get_or_create_workspace(ws1)
        w2 = await sessions.get_or_create_workspace(ws2)
        s1 = await sessions.create_session(
            workspace_id=w1.id, model="t:m", mode="build", title="s1"
        )
        s1_other = await sessions.create_session(
            workspace_id=w1.id, model="t:m", mode="build", title="s1-other"
        )
        s2 = await sessions.create_session(
            workspace_id=w2.id, model="t:m", mode="build", title="s2"
        )
        run1, _ = await sessions.start_run(
            session_id=s1.id,
            workspace_id=w1.id,
            model="t:m",
            mode="build",
            config_hash=compute_config_hash({"mode": "build"}),
        )
        receipts = ReceiptService(db)

        script = (
            "import sys; "
            "print('HEAD_' * 2000); "
            f"print('MIDDLE_SENTINEL_ERROR {synth_secret}'); "
            "print('TAIL_' * 2000); "
            "print('STDERR_UNIQUE_TOKEN', file=sys.stderr)"
        )
        args: dict[str, object] = {"command": ["python", "-c", script], "relative_cwd": "."}
        op = await receipts.record_proposal(
            run_id=run1.id, tool_call_id="p3-big", tool_name="run_command", arguments=args
        )
        res = await run_controlled_command(
            workspace_root=ws1,
            command=["python", "-c", script],
            relative_cwd=".",
            tool_execution_id=op.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op.arguments_hash,
            arguments=args,
            developer_decision="approve",
        )
        assert res.truncated is True
        assert "MIDDLE_SENTINEL_ERROR" not in res.stdout
        assert synth_secret not in res.stdout

        reader_tool = build_read_tool_output_tool(receipts=receipts)
        rt_ok = SimpleNamespace(context=SimpleNamespace(session_id=s1.id, workspace_id=w1.id))
        rt_other_sess = SimpleNamespace(
            context=SimpleNamespace(session_id=s1_other.id, workspace_id=w1.id)
        )
        rt_other_ws = SimpleNamespace(context=SimpleNamespace(session_id=s2.id, workspace_id=w2.id))

        # Page through stdout and find MIDDLE_SENTINEL_ERROR with secret redacted.
        page1 = await reader_tool.coroutine(
            receipt_id=op.id, stream="stdout", offset=0, limit=12000, runtime=rt_ok
        )
        assert "has_more=True" in page1
        assert "MIDDLE_SENTINEL_ERROR" in page1
        assert synth_secret not in page1
        assert "discarded_beyond_capture=False" in page1

        # Separate stderr retrieval.
        err_page = await reader_tool.coroutine(
            receipt_id=op.id, stream="stderr", offset=0, limit=4000, runtime=rt_ok
        )
        assert "STDERR_UNIQUE_TOKEN" in err_page
        assert "has_more=False" in err_page

        # Validation errors.
        assert "ERROR:" in await reader_tool.coroutine(
            receipt_id=op.id, stream="stdout", offset=-1, limit=100, runtime=rt_ok
        )
        assert "ERROR:" in await reader_tool.coroutine(
            receipt_id=op.id, stream="stdout", offset=0, limit=99999, runtime=rt_ok
        )
        assert "ERROR:" in await reader_tool.coroutine(
            receipt_id="  ", stream="stdout", offset=0, limit=100, runtime=rt_ok
        )

        # Cross-session and cross-workspace isolation denied identically.
        deny_sess = await reader_tool.coroutine(
            receipt_id=op.id, stream="stdout", offset=0, limit=100, runtime=rt_other_sess
        )
        deny_ws = await reader_tool.coroutine(
            receipt_id=op.id, stream="stdout", offset=0, limit=100, runtime=rt_other_ws
        )
        assert deny_sess.startswith("DENIED:")
        assert deny_ws == deny_sess


@pytest.mark.asyncio
async def test_phase3_session_output_retention_preserves_metadata(tmp_path: Path) -> None:
    """Retention prunes old stdout/stderr payloads while keeping status and exit_code."""
    from types import SimpleNamespace

    from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.tools.commands import (
        _enforce_session_output_retention,
        build_read_tool_output_tool,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    async with ApplicationDatabase(tmp_path / "app.sqlite3") as db:
        sessions = SessionService(db)
        w = await sessions.get_or_create_workspace(ws)
        s = await sessions.create_session(workspace_id=w.id, model="t:m", mode="build", title="r")
        run, _ = await sessions.start_run(
            session_id=s.id,
            workspace_id=w.id,
            model="t:m",
            mode="build",
            config_hash=compute_config_hash({"mode": "build"}),
        )
        receipts = ReceiptService(db)
        args: dict[str, object] = {"command": ["python", "-V"], "relative_cwd": "."}
        op1 = await receipts.record_proposal(
            run_id=run.id, tool_call_id="ret-1", tool_name="run_command", arguments=args
        )
        await receipts.transition_tool(
            tool_execution_id=op1.id,
            new_status="succeeded",
            result={"stdout": "A" * 500, "stderr": "", "truncated": True},
            exit_code=0,
        )
        op2 = await receipts.record_proposal(
            run_id=run.id, tool_call_id="ret-2", tool_name="run_command", arguments=args
        )
        await receipts.transition_tool(
            tool_execution_id=op2.id,
            new_status="failed",
            result={"stdout": "B" * 500, "stderr": "boom", "truncated": False},
            exit_code=1,
            error="Exit code 1",
        )
        pruned_count = await _enforce_session_output_retention(
            receipts, op2.id, max_session_bytes=700
        )
        assert pruned_count == 1

        # Older receipt metadata (status/exit_code) stays intact.
        cur = await db.connection.execute(
            "SELECT status, exit_code FROM tool_executions WHERE id = ?", (op1.id,)
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == "succeeded" and row[1] == 0

        # Reading pruned receipt reports discarded_beyond_capture=True honestly.
        reader = build_read_tool_output_tool(receipts=receipts)
        rt = SimpleNamespace(context=SimpleNamespace(session_id=s.id, workspace_id=w.id))
        out = await reader.coroutine(
            receipt_id=op1.id, stream="stdout", offset=0, limit=100, runtime=rt
        )
        assert "discarded_beyond_capture=True" in out
        assert "pruned:" in out
        # Newest receipt remains intact.
        out2 = await reader.coroutine(
            receipt_id=op2.id, stream="stderr", offset=0, limit=100, runtime=rt
        )
        assert "boom" in out2
        assert "discarded_beyond_capture=False" in out2


@pytest.mark.asyncio
async def test_phase4_background_lifecycle_live_logs_redaction_and_isolation(
    tmp_path: Path,
) -> None:
    """Cover start, status, live redacted read_tool_output, stop, and cross-session denial."""
    import asyncio
    from types import SimpleNamespace

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage import ApplicationDatabase, SessionService
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.permissions import PermissionPolicy
    from coding_agent.workspace.tools.commands import (
        build_read_tool_output_tool,
        cleanup_session_background_processes,
        get_background_process_status,
        start_background_command,
        stop_background_process,
    )

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    script = (
        "import sys, time\n"
        "print('READY_OK token=sk-1234567890abcdef', flush=True)\n"
        "print('ERR_BOOT', file=sys.stderr, flush=True)\n"
        "time.sleep(30)\n"
    )
    (ws1 / "srv.py").write_text(script, encoding="utf-8")

    db_path = tmp_path / "app.sqlite3"
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        w1 = await sessions.get_or_create_workspace(ws1)
        w2 = await sessions.get_or_create_workspace(ws2)
        s1 = await sessions.create_session(
            workspace_id=w1.id, title="S1", model="openai:gpt-4o-mini", mode="build"
        )
        s2 = await sessions.create_session(
            workspace_id=w2.id, title="S2", model="openai:gpt-4o-mini", mode="build"
        )
        r1, _ = await sessions.start_run(
            session_id=s1.id, workspace_id=w1.id, model="m", mode="build", config_hash="h1"
        )
        perms = PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
        policy = PermissionPolicy(perms)
        args = {"command": ["python", "srv.py"], "relative_cwd": ".", "action": "start"}
        op = await receipts.record_proposal(
            run_id=r1.id, tool_call_id="bg-1", tool_name="run_command", arguments=args
        )
        handle = await start_background_command(
            workspace_root=ws1,
            command=["python", "srv.py"],
            relative_cwd=".",
            tool_execution_id=op.id,
            session_id=s1.id,
            workspace_id=w1.id,
            run_id=r1.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op.arguments_hash,
            arguments=args,
            developer_decision="approve",
            use_docker=False,
        )
        try:
            for _ in range(40):
                out_text, _ = handle.stdout_buf.snapshot_text()
                err_text, _ = handle.stderr_buf.snapshot_text()
                if "READY_OK" in out_text and "ERR_BOOT" in err_text:
                    break
                await asyncio.sleep(0.05)

            st = await get_background_process_status(
                process_id=op.id, session_id=s1.id, workspace_id=w1.id, receipts=receipts
            )
            assert "status=running" in st
            assert "READY_OK" in st
            assert "sk-1234567890abcdef" not in st
            assert "[REDACTED]" in st

            # Live incremental read_tool_output works while running (stdout + stderr).
            reader = build_read_tool_output_tool(receipts=receipts)
            rt1 = SimpleNamespace(context=SimpleNamespace(session_id=s1.id, workspace_id=w1.id))
            live_out = await reader.coroutine(
                receipt_id=op.id, stream="stdout", offset=0, limit=200, runtime=rt1
            )
            assert "running=True" in live_out
            assert "READY_OK" in live_out
            assert "sk-1234567890abcdef" not in live_out
            live_err = await reader.coroutine(
                receipt_id=op.id, stream="stderr", offset=0, limit=200, runtime=rt1
            )
            assert "ERR_BOOT" in live_err

            # Cross-session isolation: S2 cannot inspect, read logs, or stop S1's process.
            rt2 = SimpleNamespace(context=SimpleNamespace(session_id=s2.id, workspace_id=w2.id))
            assert "DENIED:" in await get_background_process_status(
                process_id=op.id, session_id=s2.id, workspace_id=w2.id, receipts=receipts
            )
            assert "DENIED:" in await stop_background_process(
                process_id=op.id, session_id=s2.id, workspace_id=w2.id, receipts=receipts
            )
            assert "DENIED:" in await reader.coroutine(
                receipt_id=op.id, stream="stdout", offset=0, limit=100, runtime=rt2
            )

            # Authorized stop terminates and persists cancelled receipt.
            stopped = await stop_background_process(
                process_id=op.id, session_id=s1.id, workspace_id=w1.id, receipts=receipts
            )
            assert "status=cancelled" in stopped
            st_after = await get_background_process_status(
                process_id=op.id, session_id=s1.id, workspace_id=w1.id, receipts=receipts
            )
            assert "status=cancelled" in st_after

            # Stale/unknown process_id denied without signaling any PID.
            assert "DENIED:" in await stop_background_process(
                process_id="nonexistent-id",
                session_id=s1.id,
                workspace_id=w1.id,
                receipts=receipts,
            )
        finally:
            await cleanup_session_background_processes(s1.id, workspace_id=w1.id)


@pytest.mark.asyncio
async def test_phase4_background_limits_lifetime_and_cleanup(tmp_path: Path) -> None:
    """Enforce per-session cap, natural failure exit, lifetime watchdog, and cleanup."""
    import asyncio

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage import ApplicationDatabase, SessionService
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.permissions import PermissionPolicy
    from coding_agent.workspace.tools.commands import (
        CommandExecutionError,
        cleanup_session_background_processes,
        get_background_process_status,
        start_background_command,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "fail.py").write_text("import sys\nprint('BOOM', file=sys.stderr)\nsys.exit(7)\n")
    (ws / "sleep.py").write_text("import time\ntime.sleep(30)\n")

    async with ApplicationDatabase(tmp_path / "app.sqlite3") as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        w = await sessions.get_or_create_workspace(ws)
        s = await sessions.create_session(
            workspace_id=w.id, title="S", model="openai:gpt-4o-mini", mode="build"
        )
        r, _ = await sessions.start_run(
            session_id=s.id, workspace_id=w.id, model="m", mode="build", config_hash="h"
        )
        perms = PermissionsConfig(command_policy="ask", allow_trusted_host_commands=True)
        policy = PermissionPolicy(perms)

        # 1. Natural startup failure recorded as failed with exit_code=7.
        args_f = {"command": ["python", "fail.py"], "relative_cwd": ".", "action": "start"}
        op_f = await receipts.record_proposal(
            run_id=r.id, tool_call_id="bg-f", tool_name="run_command", arguments=args_f
        )
        h_f = await start_background_command(
            workspace_root=ws,
            command=["python", "fail.py"],
            tool_execution_id=op_f.id,
            session_id=s.id,
            workspace_id=w.id,
            run_id=r.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op_f.arguments_hash,
            arguments=args_f,
            developer_decision="approve",
            use_docker=False,
        )
        assert h_f.watch_task is not None
        await asyncio.wait_for(h_f.watch_task, timeout=10.0)
        st_f = await get_background_process_status(
            process_id=op_f.id, session_id=s.id, workspace_id=w.id, receipts=receipts
        )
        assert "status=failed" in st_f and "exit_code=7" in st_f and "BOOM" in st_f

        # 2. Lifetime watchdog terminates stuck process as uncertain.
        args_t = {"command": ["python", "sleep.py"], "relative_cwd": ".", "action": "start"}
        op_t = await receipts.record_proposal(
            run_id=r.id, tool_call_id="bg-t", tool_name="run_command", arguments=args_t
        )
        h_t = await start_background_command(
            workspace_root=ws,
            command=["python", "sleep.py"],
            tool_execution_id=op_t.id,
            session_id=s.id,
            workspace_id=w.id,
            run_id=r.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op_t.arguments_hash,
            arguments=args_t,
            developer_decision="approve",
            use_docker=False,
            lifetime_seconds=1,
        )
        assert h_t.watch_task is not None
        await asyncio.wait_for(h_t.watch_task, timeout=10.0)
        st_t = await get_background_process_status(
            process_id=op_t.id, session_id=s.id, workspace_id=w.id, receipts=receipts
        )
        assert "status=uncertain" in st_t

        # 3. Per-session active process cap enforced & cleanup releases all.
        args_c = {"command": ["python", "sleep.py"], "relative_cwd": ".", "action": "start"}
        op_1 = await receipts.record_proposal(
            run_id=r.id, tool_call_id="bg-c1", tool_name="run_command", arguments=args_c
        )
        op_2 = await receipts.record_proposal(
            run_id=r.id, tool_call_id="bg-c2", tool_name="run_command", arguments=args_c
        )
        await start_background_command(
            workspace_root=ws,
            command=["python", "sleep.py"],
            tool_execution_id=op_1.id,
            session_id=s.id,
            workspace_id=w.id,
            run_id=r.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op_1.arguments_hash,
            arguments=args_c,
            developer_decision="approve",
            use_docker=False,
            max_processes_per_session=1,
        )
        try:
            with pytest.raises(CommandExecutionError, match="limit reached"):
                await start_background_command(
                    workspace_root=ws,
                    command=["python", "sleep.py"],
                    tool_execution_id=op_2.id,
                    session_id=s.id,
                    workspace_id=w.id,
                    run_id=r.id,
                    mode="build",
                    policy=policy,
                    receipts=receipts,
                    expected_arguments_hash=op_2.arguments_hash,
                    arguments=args_c,
                    developer_decision="approve",
                    use_docker=False,
                    max_processes_per_session=1,
                )
        finally:
            cleaned = await cleanup_session_background_processes(s.id, workspace_id=w.id)
            assert cleaned == 1


@pytest.mark.asyncio
async def test_phase4_no_silent_docker_fallback_and_verification_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject silent Docker->host fallback and classify background lifecycle honestly."""
    from coding_agent.agent.coder import _classify_verification_status
    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage import ApplicationDatabase, SessionService
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.permissions import PermissionPolicy
    from coding_agent.workspace.tools import commands as cmd_mod

    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: False)
    ws = tmp_path / "ws"
    ws.mkdir()
    async with ApplicationDatabase(tmp_path / "app.sqlite3") as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        w = await sessions.get_or_create_workspace(ws)
        s = await sessions.create_session(
            workspace_id=w.id, title="S", model="openai:gpt-4o-mini", mode="build"
        )
        r, _ = await sessions.start_run(
            session_id=s.id, workspace_id=w.id, model="m", mode="build", config_hash="h"
        )
        policy = PermissionPolicy(PermissionsConfig(allow_trusted_host_commands=False))
        args = {"command": ["python", "-V"], "relative_cwd": ".", "action": "start"}
        op = await receipts.record_proposal(
            run_id=r.id, tool_call_id="bg-dk", tool_name="run_command", arguments=args
        )
        with pytest.raises(cmd_mod.CommandExecutionError, match="Docker isolation is unavailable"):
            await cmd_mod.start_background_command(
                workspace_root=ws,
                command=["python", "-V"],
                tool_execution_id=op.id,
                session_id=s.id,
                workspace_id=w.id,
                run_id=r.id,
                mode="build",
                policy=policy,
                receipts=receipts,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision="approve",
                use_docker=True,
            )

    # Verification status: starting a server alone is NOT passed and NOT falsely blocked.
    start_ev = ("run_command", "status=running process_id=abc123 truncated=False env_limited=False")
    probe_ok = ("run_command", "status=succeeded exit_code=0 truncated=False env_limited=False")
    stop_ev = ("run_command", "status=cancelled process_id=abc123 exit_code=None env_limited=False")
    assert _classify_verification_status([start_ev]) == "not_run"
    assert _classify_verification_status([start_ev, probe_ok, stop_ev]) == "passed"
    assert _classify_verification_status([start_ev, stop_ev]) == "not_run"
    # Mode & policy enforcement for status/stop.
    p_ask = PermissionPolicy(PermissionsConfig(command_policy="ask"))
    assert (
        p_ask.evaluate(mode="ask", tool_name="run_command", arguments={"action": "status"}).decision
        == "deny"
    )
    assert (
        p_ask.evaluate(mode="plan", tool_name="run_command", arguments={"action": "stop"}).decision
        == "deny"
    )
    assert (
        p_ask.evaluate(
            mode="build", tool_name="run_command", arguments={"action": "status"}
        ).decision
        == "allow"
    )
    assert (
        p_ask.evaluate(mode="build", tool_name="run_command", arguments={"action": "stop"}).decision
        == "allow"
    )
    p_deny = PermissionPolicy(PermissionsConfig(command_policy="deny"))
    assert (
        p_deny.evaluate(
            mode="build", tool_name="run_command", arguments={"action": "status"}
        ).decision
        == "deny"
    )


@pytest.mark.asyncio
async def test_phase4_restart_stale_cleanup_failure_and_concurrent_cap(tmp_path: Path) -> None:
    """Verify stale restart honesty, retryable cleanup failures, isolation, and start cap."""
    import asyncio

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage import ApplicationDatabase, SessionService
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.workspace.permissions import PermissionPolicy
    from coding_agent.workspace.tools.commands import (
        _MANAGED_PROCESSES,
        CommandExecutionError,
        cleanup_session_background_processes,
        start_background_command,
        stop_background_process,
    )

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "sleep.py").write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    (ws2 / "sleep.py").write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    async with ApplicationDatabase(tmp_path / "app.sqlite3") as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        w1 = await sessions.get_or_create_workspace(ws1)
        w2 = await sessions.get_or_create_workspace(ws2)
        s1 = await sessions.create_session(
            workspace_id=w1.id, title="S1", model="openai:gpt-4o-mini", mode="build"
        )
        s2 = await sessions.create_session(
            workspace_id=w2.id, title="S2", model="openai:gpt-4o-mini", mode="build"
        )
        r1, _ = await sessions.start_run(
            session_id=s1.id, workspace_id=w1.id, model="m", mode="build", config_hash="h1"
        )
        r2, _ = await sessions.start_run(
            session_id=s2.id, workspace_id=w2.id, model="m", mode="build", config_hash="h2"
        )
        policy = PermissionPolicy(PermissionsConfig(allow_trusted_host_commands=True))

        # 1. Stale 'running' receipt after restart returns uncertain and signals no PID.
        args_stale = {"command": ["python", "sleep.py"], "relative_cwd": ".", "action": "start"}
        op_stale = await receipts.record_proposal(
            run_id=r1.id, tool_call_id="stale-1", tool_name="run_command", arguments=args_stale
        )
        await receipts.transition_tool(tool_execution_id=op_stale.id, new_status="running")
        res_stale = await stop_background_process(
            process_id=op_stale.id, session_id=s1.id, workspace_id=w1.id, receipts=receipts
        )
        assert "status=uncertain" in res_stale
        assert "no host PID was signaled" in res_stale

        # 2. Concurrent starts respect max_processes_per_session=1 via slot reservation.
        op_a = await receipts.record_proposal(
            run_id=r1.id, tool_call_id="conc-a", tool_name="run_command", arguments=args_stale
        )
        op_b = await receipts.record_proposal(
            run_id=r1.id, tool_call_id="conc-b", tool_name="run_command", arguments=args_stale
        )
        results = await asyncio.gather(
            start_background_command(
                workspace_root=ws1,
                command=["python", "sleep.py"],
                tool_execution_id=op_a.id,
                session_id=s1.id,
                workspace_id=w1.id,
                run_id=r1.id,
                mode="build",
                policy=policy,
                receipts=receipts,
                expected_arguments_hash=op_a.arguments_hash,
                arguments=args_stale,
                developer_decision="approve",
                use_docker=False,
                max_processes_per_session=1,
            ),
            start_background_command(
                workspace_root=ws1,
                command=["python", "sleep.py"],
                tool_execution_id=op_b.id,
                session_id=s1.id,
                workspace_id=w1.id,
                run_id=r1.id,
                mode="build",
                policy=policy,
                receipts=receipts,
                expected_arguments_hash=op_b.arguments_hash,
                arguments=args_stale,
                developer_decision="approve",
                use_docker=False,
                max_processes_per_session=1,
            ),
            return_exceptions=True,
        )
        ok_handles = [item for item in results if not isinstance(item, BaseException)]
        errs = [item for item in results if isinstance(item, CommandExecutionError)]
        assert len(ok_handles) == 1
        assert len(errs) == 1 and "limit reached" in str(errs[0])
        active_h = ok_handles[0]

        # 3. Cleanup failure retains handle and logs for retry; unrelated session untouched.
        op_s2 = await receipts.record_proposal(
            run_id=r2.id, tool_call_id="s2-1", tool_name="run_command", arguments=args_stale
        )
        h_s2 = await start_background_command(
            workspace_root=ws2,
            command=["python", "sleep.py"],
            tool_execution_id=op_s2.id,
            session_id=s2.id,
            workspace_id=w2.id,
            run_id=r2.id,
            mode="build",
            policy=policy,
            receipts=receipts,
            expected_arguments_hash=op_s2.arguments_hash,
            arguments=args_stale,
            developer_decision="approve",
            use_docker=False,
        )
        try:
            orig_transition = receipts.transition_tool

            async def _fail_once(**kwargs):  # type: ignore[no-untyped-def]
                raise RuntimeError("simulated sqlite write error")

            receipts.transition_tool = _fail_once  # type: ignore[method-assign]
            fail_errors: list[str] = []
            cleaned_fail = await cleanup_session_background_processes(
                s1.id, workspace_id=w1.id, errors=fail_errors
            )
            assert cleaned_fail == 0
            assert len(fail_errors) == 1
            assert active_h.process_id in _MANAGED_PROCESSES
            assert h_s2.process_id in _MANAGED_PROCESSES and not h_s2.finalized

            # Restore persistence and confirm retry finalizes cleanly.
            receipts.transition_tool = orig_transition  # type: ignore[method-assign]
            retry_errors: list[str] = []
            cleaned_ok = await cleanup_session_background_processes(
                s1.id, workspace_id=w1.id, errors=retry_errors
            )
            assert cleaned_ok == 1
            assert retry_errors == []
            assert active_h.process_id not in _MANAGED_PROCESSES
            assert h_s2.process_id in _MANAGED_PROCESSES and not h_s2.finalized
        finally:
            await cleanup_session_background_processes(s1.id, workspace_id=w1.id)
            await cleanup_session_background_processes(s2.id, workspace_id=w2.id)
