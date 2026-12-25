"""Controlled one-shot ``run_command`` adapter with receipts and fail-closed isolation.

Deliberately avoids persistent shells and arbitrary shell strings: every
invocation takes a validated executable/argument array, enforces permission
revalidation and working-directory containment, commits a durable ``running``
receipt before launching, drains output incrementally within bounds without
blocking the asyncio event loop, and never blindly retries uncertain outcomes.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from langgraph.types import interrupt

from coding_agent.config.schema import AgentMode, PermissionsConfig
from coding_agent.workspace.permissions import (
    DEFAULT_IGNORED_DIRS,
    PermissionPolicy,
    is_restricted_path,
    redact_secrets,
    sanitize_arguments,
)
from coding_agent.workspace.permissions import (
    PermissionError as PolicyPermissionError,
)

if TYPE_CHECKING:
    from coding_agent.storage.receipts import ReceiptService

DEFAULT_COMMAND_TIMEOUT_SECONDS = 30
DEFAULT_MAX_OUTPUT_CHARS = 50_000
DEFAULT_DOCKER_IMAGE = "python:3.12-alpine"
MAX_DOCKER_STAGE_BYTES = 50_000_000

PERMITTED_VERIFICATION_EXECUTABLES: frozenset[str] = frozenset(
    {"pytest", "ruff", "mypy", "python", "python3", "uv", "git"}
)
DOCKER_AVAILABLE_EXECUTABLES: frozenset[str] = frozenset({"python", "python3"})


class CommandExecutionError(RuntimeError):
    """Raised when a command fails validation, isolation, or safety checks."""


@dataclass(frozen=True)
class CommandResult:
    """Observed bounded outcome of one controlled one-shot command."""

    command: tuple[str, ...]
    cwd: Path
    status: Literal["succeeded", "failed", "uncertain"]
    exit_code: int | None
    stdout: str
    stderr: str
    truncated: bool


@dataclass(frozen=True)
class ExecutionEnvironmentInfo:
    """Read-only summary of the active command execution backend and tools."""

    backend: Literal["docker", "trusted_host", "unavailable"]
    image: str | None
    available_executables: tuple[str, ...]
    gui_status: Literal["unavailable", "library_present_unverified"]


def detect_execution_environment(
    workspace_root: Path,
    permissions: PermissionsConfig,
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> ExecutionEnvironmentInfo:
    """Report active backend, allowlisted executables, and honest GUI status.

    Never claims GUI execution is verified solely because ``_tkinter`` is
    importable; reports ``"library_present_unverified"`` when the module exists
    on an authorized host backend.
    """
    if not permissions.allow_trusted_host_commands and docker_isolation_available():
        return ExecutionEnvironmentInfo(
            backend="docker",
            image=docker_image,
            available_executables=tuple(sorted(DOCKER_AVAILABLE_EXECUTABLES)),
            gui_status="unavailable",
        )
    if permissions.allow_trusted_host_commands:
        found: list[str] = []
        for exe in sorted(PERMITTED_VERIFICATION_EXECUTABLES):
            try:
                _resolve_trusted_executable(exe, workspace_root)
            except CommandExecutionError:
                continue
            found.append(exe)
        has_tk_lib = False
        try:
            import importlib.util

            has_tk_lib = importlib.util.find_spec("_tkinter") is not None
        except (ImportError, ValueError):
            has_tk_lib = False
        return ExecutionEnvironmentInfo(
            backend="trusted_host",
            image=None,
            available_executables=tuple(found),
            gui_status="library_present_unverified" if has_tk_lib else "unavailable",
        )
    return ExecutionEnvironmentInfo(
        backend="unavailable",
        image=None,
        available_executables=(),
        gui_status="unavailable",
    )


def _validate_cwd(workspace_root: Path, relative_cwd: str) -> Path:
    """Validate that command working directory stays inside the workspace."""
    canonical_root = workspace_root.resolve(strict=True)
    cleaned = relative_cwd.replace("\\", "/").strip()
    if not cleaned or cleaned in {".", "/"}:
        return canonical_root
    if ".." in Path(cleaned).parts:
        raise CommandExecutionError(
            f"Command working directory traversal denied: '{relative_cwd}'."
        )
    try:
        target = (canonical_root / cleaned.lstrip("/")).resolve(strict=True)
    except OSError as exc:
        raise CommandExecutionError(
            f"Command working directory does not exist or cannot be resolved: '{relative_cwd}'."
        ) from exc
    if not target.is_relative_to(canonical_root) or not target.is_dir():
        raise CommandExecutionError(
            f"Command working directory escapes workspace or is not a directory: '{relative_cwd}'."
        )
    return target


def _is_trusted_host_python(raw_exe: str) -> bool:
    """Return True only when ``raw_exe`` resolves to the running Python interpreter."""
    try:
        return Path(raw_exe).resolve(strict=True) == Path(sys.executable).resolve(strict=True)
    except OSError:
        return False


def _validate_command_array(command: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Validate executable/argument array and reject shells or untrusted paths."""
    if not command:
        raise CommandExecutionError("Command array must not be empty.")
    raw_exe = str(command[0])
    exe_name = Path(raw_exe).name.lower()
    stem = exe_name[:-4] if exe_name.endswith(".exe") else exe_name
    if stem in {"sh", "bash", "zsh", "cmd", "powershell", "pwsh"}:
        raise CommandExecutionError(
            f"Shell executable '{raw_exe}' is disallowed; pass a direct executable array."
        )
    has_path = any(sep in raw_exe for sep in ("/", "\\", ":"))
    if has_path and not _is_trusted_host_python(raw_exe):
        raise CommandExecutionError(
            f"Executable path '{raw_exe}' is disallowed; pass a bare allowlisted command name."
        )
    if stem not in PERMITTED_VERIFICATION_EXECUTABLES:
        raise CommandExecutionError(
            f"Executable '{raw_exe}' is not in the permitted verification allowlist."
        )
    return tuple(str(part) for part in command)


def _resolve_trusted_executable(raw_exe: str, workspace_root: Path) -> str:
    """Resolve an allowlisted command from trusted PATH, never the untrusted workspace."""
    canonical_root = workspace_root.resolve(strict=True)
    if _is_trusted_host_python(raw_exe):
        abs_python = Path(os.path.abspath(sys.executable))
        if abs_python.is_relative_to(canonical_root):
            raise CommandExecutionError("Refusing to execute workspace-local Python interpreter.")
        return str(abs_python)

    raw_path_env = os.environ.get("PATH", "")
    safe_entries: list[str] = []
    for entry in raw_path_env.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned or cleaned in {".", "./", ".\\"}:
            continue
        try:
            entry_resolved = Path(cleaned).resolve(strict=False)
        except OSError:
            continue
        if entry_resolved.is_relative_to(canonical_root):
            continue
        safe_entries.append(cleaned)

    exe_path = shutil.which(raw_exe, path=os.pathsep.join(safe_entries))
    if exe_path is None:
        raise CommandExecutionError(f"Trusted executable not found on PATH: '{raw_exe}'.")
    # Check both unresolved launch path and symlink target, then return the
    # unresolved absolute path so POSIX venv interpreters keep pyvenv.cfg active.
    abs_exe = Path(os.path.abspath(exe_path))
    try:
        resolved = abs_exe.resolve(strict=True)
    except OSError as exc:
        raise CommandExecutionError(
            f"Trusted executable '{raw_exe}' cannot be accessed or resolved: {exc}"
        ) from exc
    candidates = (abs_exe, resolved, *(parent.resolve() for parent in abs_exe.parents))
    if any(path.is_relative_to(canonical_root) for path in candidates):
        raise CommandExecutionError(f"Refusing to execute workspace-local binary '{raw_exe}'.")
    return str(abs_exe)


def _stage_sanitized_workspace(
    canonical_root: Path,
    *,
    deny_globs: tuple[str, ...],
    ignored_dirs: tuple[str, ...],
    max_total_bytes: int = MAX_DOCKER_STAGE_BYTES,
) -> tempfile.TemporaryDirectory[str]:
    """Copy only non-restricted workspace files into an isolated staging directory."""
    staging = tempfile.TemporaryDirectory(prefix="coding-agent-stage-")
    stage_root = Path(staging.name)
    total_bytes = 0

    def _raise_walk_error(exc: OSError) -> None:
        raise exc

    try:
        for dirpath, dirnames, filenames in os.walk(
            canonical_root, followlinks=False, onerror=_raise_walk_error
        ):
            current_dir = Path(dirpath)
            rel_dir = current_dir.relative_to(canonical_root)
            if rel_dir != Path("."):
                (stage_root / rel_dir).mkdir(parents=True, exist_ok=True)
            dirnames[:] = [
                name
                for name in dirnames
                if is_restricted_path(
                    (rel_dir / name).as_posix(),
                    deny_globs=deny_globs,
                    ignored_dirs=ignored_dirs,
                )
                is None
                and not (current_dir / name).is_symlink()
            ]
            for filename in filenames:
                src_file = current_dir / filename
                rel_posix = (rel_dir / filename).as_posix()
                if (
                    is_restricted_path(rel_posix, deny_globs=deny_globs, ignored_dirs=ignored_dirs)
                    is not None
                ):
                    continue
                if src_file.is_symlink():
                    continue
                try:
                    resolved = src_file.resolve(strict=True)
                except OSError:
                    continue
                if not resolved.is_relative_to(canonical_root) or not resolved.is_file():
                    continue
                resolved_rel = resolved.relative_to(canonical_root).as_posix()
                if (
                    is_restricted_path(
                        resolved_rel, deny_globs=deny_globs, ignored_dirs=ignored_dirs
                    )
                    is not None
                ):
                    continue
                size = resolved.stat().st_size
                total_bytes += size
                if total_bytes > max_total_bytes:
                    raise CommandExecutionError(
                        "Workspace exceeds safe Docker staging limit; aborting isolated run."
                    )
                dst_file = stage_root / rel_posix
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved, dst_file)
    except OSError as exc:
        staging.cleanup()
        raise CommandExecutionError(
            f"Failed to stage sanitized workspace for Docker execution: {exc}"
        ) from exc
    except BaseException:
        staging.cleanup()
        raise
    return staging


_HEADLESS_DOCKER_MARKERS: tuple[str, ...] = (
    "no module named '_tkinter'",
    "libtk",
    "libtcl",
    "no display name",
    "cannot connect to x server",
)


def _annotate_docker_env_limitation(stderr: str, *, image: str) -> str:
    """Append a concise environment hint when headless Docker lacks GUI/system libs."""
    lower = stderr.lower()
    if any(marker in lower for marker in _HEADLESS_DOCKER_MARKERS):
        hint = (
            f"\n[env: headless Docker image '{image}' lacks GUI/system libraries; "
            "report entrypoint verification as BLOCKED instead of retrying package installs "
            "or claiming full completion]"
        )
        if "[env:" not in stderr:
            return stderr + hint
    return stderr


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    """Bound captured output length and report truncation explicitly."""
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


async def _drain_stream_bounded(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
) -> tuple[str, bool]:
    """Incrementally read a subprocess pipe, retaining at most ``max_bytes``."""
    if stream is None:
        return "", False
    buf = bytearray()
    overflow = False
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            break
        remaining = max_bytes - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                overflow = True
        else:
            overflow = True
    return buf.decode("utf-8", errors="replace"), overflow


async def _stop_docker_container(docker_exe: str, container_name: str) -> None:
    """Best-effort stop (with ``kill`` fallback) for a timed-out Docker container."""
    with contextlib.suppress(OSError):
        stop_proc = await asyncio.create_subprocess_exec(
            docker_exe,
            "stop",
            "-t",
            "2",
            container_name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(stop_proc.wait(), timeout=10.0)
            return
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, OSError):
                stop_proc.kill()
        kill_proc = await asyncio.create_subprocess_exec(
            docker_exe,
            "kill",
            container_name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(kill_proc.wait(), timeout=5.0)


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Terminate a subprocess and its descendant process tree on Windows or POSIX."""
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        taskkill_exe = shutil.which("taskkill")
        if taskkill_exe is not None:
            try:
                tk = await asyncio.create_subprocess_exec(
                    taskkill_exe,
                    "/T",
                    "/F",
                    "/PID",
                    str(proc.pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                if await asyncio.wait_for(tk.wait(), timeout=5.0) == 0:
                    return
            except (OSError, TimeoutError):
                pass
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()


async def _run_bounded_async_subprocess(
    cmd: tuple[str, ...],
    *,
    cwd: Path | None,
    timeout_seconds: int,
    max_output_chars: int,
    docker_stop: tuple[str, str] | None = None,
) -> tuple[int | None, str, str, bool, bool]:
    """Run an async subprocess with incremental bounded pipe draining.

    Returns ``(exit_code, stdout, stderr, truncated, timed_out)``.
    """
    max_bytes = max(1, max_output_chars * 4)
    spawn_kwargs: dict[str, object] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if sys.platform == "win32"
        else {"start_new_session": True}
    )
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **spawn_kwargs,  # type: ignore[arg-type]
    )
    out_task = asyncio.create_task(_drain_stream_bounded(proc.stdout, max_bytes))
    err_task = asyncio.create_task(_drain_stream_bounded(proc.stderr, max_bytes))
    try:
        exit_code = await asyncio.wait_for(proc.wait(), timeout=timeout_seconds)
        (raw_out, out_over), (raw_err, err_over) = await asyncio.gather(out_task, err_task)
    except asyncio.CancelledError:
        await _kill_process_tree(proc)
        if docker_stop is not None:
            await _stop_docker_container(docker_stop[0], docker_stop[1])
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        for task in (out_task, err_task):
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(out_task, err_task, return_exceptions=True)
        raise
    except TimeoutError:
        await _kill_process_tree(proc)
        if docker_stop is not None:
            await _stop_docker_container(docker_stop[0], docker_stop[1])
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        partial_out = ""
        partial_err = ""
        partial_trunc = False
        try:
            (raw_out, out_over), (raw_err, err_over) = await asyncio.wait_for(
                asyncio.gather(out_task, err_task), timeout=1.0
            )
            partial_out, out_trunc = _truncate(raw_out, max_output_chars)
            partial_err, err_trunc = _truncate(raw_err, max_output_chars)
            partial_trunc = out_over or err_over or out_trunc or err_trunc
        except asyncio.CancelledError:
            for task in (out_task, err_task):
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(out_task, err_task, return_exceptions=True)
            raise
        except (TimeoutError, OSError):
            for task in (out_task, err_task):
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(out_task, err_task, return_exceptions=True)
        return None, partial_out, partial_err, partial_trunc, True

    stdout, out_trunc = _truncate(raw_out, max_output_chars)
    stderr, err_trunc = _truncate(raw_err, max_output_chars)
    return exit_code, stdout, stderr, (out_over or err_over or out_trunc or err_trunc), False


async def _ensure_not_uncertain(receipts: ReceiptService, tool_execution_id: str) -> None:
    """Refuse blind retry when an existing receipt is already ``uncertain``."""
    cursor = await receipts.db.connection.execute(
        "SELECT status FROM tool_executions WHERE id = ?",
        (tool_execution_id,),
    )
    row = await cursor.fetchone()
    if row is not None and row["status"] == "uncertain":
        raise CommandExecutionError(
            f"Operation '{tool_execution_id}' has an uncertain prior outcome; refusing blind retry."
        )


def docker_isolation_available(*, timeout_seconds: int = 5) -> bool:
    """Return True when the Docker CLI and daemon are reachable locally."""
    docker_exe = shutil.which("docker")
    if docker_exe is None:
        return False
    try:
        completed = subprocess.run(
            (docker_exe, "info", "--format", "{{.ServerVersion}}"),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


async def run_controlled_command(
    *,
    workspace_root: Path,
    command: list[str] | tuple[str, ...],
    relative_cwd: str = ".",
    tool_execution_id: str,
    mode: AgentMode,
    policy: PermissionPolicy,
    receipts: ReceiptService,
    expected_arguments_hash: str,
    arguments: dict[str, object],
    developer_decision: str | None,
    timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    isolation_available: bool = False,
) -> CommandResult:
    """Validate, authorize, receipt, and execute one bounded one-shot command."""
    policy.revalidate(
        mode=mode,
        tool_name="run_command",
        arguments=arguments,
        expected_arguments_hash=expected_arguments_hash,
        developer_decision=developer_decision,
    )
    if not isolation_available and not policy.config.allow_trusted_host_commands:
        raise CommandExecutionError(
            "Command isolation is unavailable and trusted host execution is disabled; "
            "failing closed."
        )

    validated_cmd = _validate_command_array(command)
    cwd = _validate_cwd(workspace_root, relative_cwd)
    await _ensure_not_uncertain(receipts, tool_execution_id)

    exe_path = _resolve_trusted_executable(validated_cmd[0], workspace_root)
    resolved_cmd = (exe_path, *validated_cmd[1:])
    await receipts.transition_tool(tool_execution_id=tool_execution_id, new_status="running")

    try:
        exit_code, stdout, stderr, truncated, timed_out = await _run_bounded_async_subprocess(
            resolved_cmd,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            max_output_chars=max_output_chars,
        )
    except asyncio.CancelledError:
        await receipts.transition_tool(
            tool_execution_id=tool_execution_id,
            new_status="cancelled",
            error="Command cancelled.",
        )
        raise
    except OSError as exc:
        msg = f"Subprocess error ({type(exc).__name__}): {exc}; outcome uncertain."
        await receipts.transition_tool(
            tool_execution_id=tool_execution_id, new_status="uncertain", error=msg
        )
        return CommandResult(
            command=resolved_cmd,
            cwd=cwd,
            status="uncertain",
            exit_code=None,
            stdout="",
            stderr=str(exc),
            truncated=False,
        )

    stdout = redact_secrets(stdout)
    stderr = redact_secrets(stderr)
    if timed_out:
        msg = f"Command timed out after {timeout_seconds}s; side effects are uncertain."
        await receipts.transition_tool(
            tool_execution_id=tool_execution_id,
            new_status="uncertain",
            result={"stdout": stdout, "stderr": stderr, "truncated": truncated},
            error=msg,
        )
        return CommandResult(
            command=resolved_cmd,
            cwd=cwd,
            status="uncertain",
            exit_code=None,
            stdout=stdout,
            stderr=stderr,
            truncated=truncated,
        )

    status: Literal["succeeded", "failed"] = "succeeded" if exit_code == 0 else "failed"
    await receipts.transition_tool(
        tool_execution_id=tool_execution_id,
        new_status=status,
        result={"stdout": stdout, "stderr": stderr, "truncated": truncated},
        exit_code=exit_code,
        error=None if status == "succeeded" else f"Exit code {exit_code}",
    )
    return CommandResult(
        command=resolved_cmd,
        cwd=cwd,
        status=status,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        truncated=truncated,
    )


async def run_isolated_docker_command(
    *,
    workspace_root: Path,
    command: list[str] | tuple[str, ...],
    relative_cwd: str = ".",
    tool_execution_id: str,
    mode: AgentMode,
    policy: PermissionPolicy,
    receipts: ReceiptService,
    expected_arguments_hash: str,
    arguments: dict[str, object],
    developer_decision: str | None,
    image: str = DEFAULT_DOCKER_IMAGE,
    timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    read_only_mount: bool = True,
) -> CommandResult:
    """Execute one command inside a constrained named Docker container.

    Fails closed if Docker is unavailable, refuses blind retry on uncertain
    receipts, drains output incrementally, and stops the container on timeout.
    """
    policy.revalidate(
        mode=mode,
        tool_name="run_command",
        arguments=arguments,
        expected_arguments_hash=expected_arguments_hash,
        developer_decision=developer_decision,
    )
    if not await asyncio.to_thread(docker_isolation_available):
        raise CommandExecutionError(
            "Docker isolation is unavailable; failing closed without host execution."
        )
    validated_cmd = _validate_command_array(command)
    container_cmd = (
        ("python", *validated_cmd[1:])
        if _is_trusted_host_python(validated_cmd[0])
        else validated_cmd
    )
    if (
        image == DEFAULT_DOCKER_IMAGE
        and container_cmd[0].lower() not in DOCKER_AVAILABLE_EXECUTABLES
    ):
        avail = ", ".join(sorted(DOCKER_AVAILABLE_EXECUTABLES))
        raise CommandExecutionError(
            f"Executable '{container_cmd[0]}' is not installed in default Docker image "
            f"'{DEFAULT_DOCKER_IMAGE}' (available: {avail}; no silent host fallback)."
        )
    canonical_root = workspace_root.resolve(strict=True)
    cwd_host = _validate_cwd(canonical_root, relative_cwd)
    rel_posix = cwd_host.relative_to(canonical_root).as_posix()
    container_cwd = "/workspace" if rel_posix == "." else f"/workspace/{rel_posix}"
    await _ensure_not_uncertain(receipts, tool_execution_id)

    if not read_only_mount:
        raise CommandExecutionError(
            "Writable Docker mounts are disabled to prevent exposing workspace secrets."
        )
    docker_exe = shutil.which("docker")
    assert docker_exe is not None
    container_name = f"coding-agent-{uuid.uuid4().hex[:12]}"
    staging = await asyncio.to_thread(
        _stage_sanitized_workspace,
        canonical_root,
        deny_globs=policy.config.deny_globs,
        ignored_dirs=policy.ignored_dirs,
    )
    docker_cmd = (
        docker_exe,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp",
        "--memory",
        "256m",
        "--cpus",
        "1",
        "--pids-limit",
        "64",
        "-v",
        f"{staging.name}:/workspace:ro",
        "-w",
        container_cwd,
        image,
        *container_cmd,
    )

    await receipts.transition_tool(tool_execution_id=tool_execution_id, new_status="running")
    try:
        try:
            exit_code, stdout, stderr, truncated, timed_out = await _run_bounded_async_subprocess(
                docker_cmd,
                cwd=None,
                timeout_seconds=timeout_seconds,
                max_output_chars=max_output_chars,
                docker_stop=(docker_exe, container_name),
            )
        except asyncio.CancelledError:
            await receipts.transition_tool(
                tool_execution_id=tool_execution_id,
                new_status="cancelled",
                error="Docker command cancelled.",
            )
            raise
        except OSError as exc:
            msg = f"Docker subprocess error ({type(exc).__name__}): {exc}; outcome uncertain."
            await receipts.transition_tool(
                tool_execution_id=tool_execution_id, new_status="uncertain", error=msg
            )
            return CommandResult(
                command=docker_cmd,
                cwd=canonical_root,
                status="uncertain",
                exit_code=None,
                stdout="",
                stderr=redact_secrets(str(exc)),
                truncated=False,
            )
    finally:
        await asyncio.to_thread(staging.cleanup)

    stdout = redact_secrets(stdout)
    stderr = redact_secrets(stderr)
    stderr = _annotate_docker_env_limitation(stderr, image=image)
    if timed_out:
        msg = f"Docker command timed out after {timeout_seconds}s; container stop requested."
        await receipts.transition_tool(
            tool_execution_id=tool_execution_id, new_status="uncertain", error=msg
        )
        return CommandResult(
            command=docker_cmd,
            cwd=canonical_root,
            status="uncertain",
            exit_code=None,
            stdout="",
            stderr=msg,
            truncated=False,
        )

    status: Literal["succeeded", "failed"] = "succeeded" if exit_code == 0 else "failed"
    await receipts.transition_tool(
        tool_execution_id=tool_execution_id,
        new_status=status,
        result={"stdout": stdout, "stderr": stderr, "truncated": truncated, "isolated": True},
        exit_code=exit_code,
        error=None if status == "succeeded" else f"Exit code {exit_code}",
    )
    return CommandResult(
        command=docker_cmd,
        cwd=canonical_root,
        status=status,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        truncated=truncated,
    )


def build_command_tools(
    *,
    permissions: PermissionsConfig,
    receipts: ReceiptService,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
) -> list[BaseTool]:
    """Create the guarded ``run_command`` LangChain tool with approval interrupts.

    Wraps controlled one-shot command execution so the primary agent cannot
    bypass permission evaluation, durable proposal/decision receipts,
    human-in-the-loop approval interrupts, or Docker-first isolation routing.

    Parameters
    ----------
    permissions:
        Validated non-secret permission policy configuration controlling mode
        allowlists and whether trusted host command execution is permitted.
    receipts:
        Durable receipt store used to record proposals, policy/developer
        decisions, and execution status transitions.

    Returns
    -------
    list[BaseTool]
        Single-element list containing the async ``run_command`` tool.

    Security
    --------
    Uses ``ToolRuntime[Any]`` to read trusted runtime context without
    introducing an upward import from ``coding_agent.agent``. The ``runtime``
    parameter is hidden from the LLM tool call schema by LangChain.
    """
    policy = PermissionPolicy(permissions, ignored_dirs=ignored_dirs)

    @tool
    async def run_command(
        command: list[str],
        runtime: ToolRuntime[Any],
        relative_cwd: str = ".",
    ) -> str:
        """Run one approved verification command array (no shell strings).

        Evaluates policy, records a durable proposal receipt reusing
        ``runtime.tool_call_id`` when present, requests developer approval via
        a LangGraph ``waiting_approval`` interrupt when required, and routes
        execution through Docker isolation first whenever available and
        trusted host execution is disabled.

        Parameters
        ----------
        command:
            Executable and argument list (never a shell command string).
        runtime:
            Injected LangChain tool runtime providing trusted context
            (``mode``, ``run_id``, ``workspace_root``) and ``tool_call_id``.
        relative_cwd:
            Working directory relative to the canonical workspace root.

        Returns
        -------
        str
            Formatted outcome containing ``status``, ``exit_code``,
            ``truncated``, ``stdout``, and ``stderr``, or a ``DENIED:`` /
            ``REJECTED`` / ``ERROR:`` message.
        """
        ctx = runtime.context
        args: dict[str, object] = {"command": list(command), "relative_cwd": relative_cwd}
        ev = policy.evaluate(mode=ctx.mode, tool_name="run_command", arguments=args)
        op = await receipts.record_proposal(
            run_id=ctx.run_id,
            tool_call_id=runtime.tool_call_id or f"cmd-{uuid.uuid4().hex[:12]}",
            tool_name="run_command",
            arguments=args,
        )
        if ev.decision == "deny":
            await receipts.record_decision(
                tool_execution_id=op.id,
                arguments_hash=op.arguments_hash,
                decision="deny",
                decision_source="policy",
                reason=ev.reason,
            )
            await receipts.transition_tool(tool_execution_id=op.id, new_status="denied")
            return f"DENIED: {ev.reason}"

        dev_decision: str | None = None
        if ev.decision == "ask":
            await receipts.transition_tool(tool_execution_id=op.id, new_status="waiting_approval")
            raw = interrupt(
                {
                    "type": "waiting_approval",
                    "tool": "run_command",
                    "arguments": sanitize_arguments(args),
                    "arguments_hash": op.arguments_hash,
                }
            )
            approval_decision: Literal["approve", "reject"] = (
                "approve" if str(raw).strip().lower() == "approve" else "reject"
            )
            dev_decision = approval_decision
            await receipts.record_decision(
                tool_execution_id=op.id,
                arguments_hash=op.arguments_hash,
                decision=approval_decision,
                decision_source="developer",
            )
            if approval_decision != "approve":
                await receipts.transition_tool(tool_execution_id=op.id, new_status="denied")
                return "REJECTED by developer: run_command was not executed."

        backend_label = "trusted_host"
        try:
            if not permissions.allow_trusted_host_commands and await asyncio.to_thread(
                docker_isolation_available
            ):
                backend_label = "docker"
                res = await run_isolated_docker_command(
                    workspace_root=ctx.workspace_root,
                    command=command,
                    relative_cwd=relative_cwd,
                    tool_execution_id=op.id,
                    mode=ctx.mode,
                    policy=policy,
                    receipts=receipts,
                    expected_arguments_hash=op.arguments_hash,
                    arguments=args,
                    developer_decision=dev_decision,
                )
            else:
                res = await run_controlled_command(
                    workspace_root=ctx.workspace_root,
                    command=command,
                    relative_cwd=relative_cwd,
                    tool_execution_id=op.id,
                    mode=ctx.mode,
                    policy=policy,
                    receipts=receipts,
                    expected_arguments_hash=op.arguments_hash,
                    arguments=args,
                    developer_decision=dev_decision,
                )
        except (PolicyPermissionError, CommandExecutionError) as exc:
            await receipts.transition_tool(
                tool_execution_id=op.id, new_status="failed", error=str(exc)
            )
            return f"ERROR: {exc}"

        return (
            f"status={res.status} exit_code={res.exit_code} "
            f"truncated={res.truncated} backend={backend_label}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )

    return [run_command]
