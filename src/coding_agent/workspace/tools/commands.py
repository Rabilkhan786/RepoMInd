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
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from langgraph.types import interrupt

from coding_agent.config.schema import (
    DEFAULT_ALLOWED_EXECUTABLES,
    DEFAULT_DOCKER_IMAGE,
    AgentMode,
    PermissionsConfig,
)
from coding_agent.workspace.permissions import (
    DEFAULT_IGNORED_DIRS,
    DISALLOWED_COMMAND_LAUNCHERS,
    DISALLOWED_SHELL_EXECUTABLES,
    PermissionPolicy,
    is_restricted_path,
    redact_secrets,
    sanitize_arguments,
)
from coding_agent.workspace.permissions import PermissionError as PolicyPermissionError

if TYPE_CHECKING:
    from coding_agent.storage.receipts import ReceiptService

DEFAULT_COMMAND_TIMEOUT_SECONDS = 30
DEFAULT_MAX_OUTPUT_CHARS = 8_000
DEFAULT_CAPTURE_MAX_BYTES = 200_000
DEFAULT_READ_TOOL_OUTPUT_LIMIT = 4_000
MAX_READ_TOOL_OUTPUT_LIMIT = 16_000
DEFAULT_SESSION_RETAINED_OUTPUT_BYTES = 2_000_000
DEFAULT_MAX_BACKGROUND_PROCESSES_PER_SESSION = 3
DEFAULT_MAX_BACKGROUND_LIFETIME_SECONDS = 300
MAX_DOCKER_STAGE_BYTES = 50_000_000
CommandAction = Literal["run", "start", "status", "stop"]

_DISALLOWED_SHELLS: frozenset[str] = DISALLOWED_SHELL_EXECUTABLES
_COMMON_DEV_EXECUTABLES: tuple[str, ...] = (
    "node",
    "npm",
    "npx",
    "tsc",
    "go",
    "cargo",
    "rustc",
    "java",
    "javac",
    "mvn",
    "gradle",
    "dotnet",
    "gcc",
    "g++",
    "clang",
    "make",
    "cmake",
)
PERMITTED_VERIFICATION_EXECUTABLES: frozenset[str] = frozenset(DEFAULT_ALLOWED_EXECUTABLES)
DOCKER_AVAILABLE_EXECUTABLES: frozenset[str] = frozenset({"python", "python3"})

_WINDOWS_NODE_CLI_SUBPATHS: dict[str, tuple[str, ...]] = {
    "npm": ("node_modules", "npm", "bin", "npm-cli.js"),
    "npx": ("node_modules", "npm", "bin", "npx-cli.js"),
    "tsc": ("node_modules", "typescript", "bin", "tsc"),
}


def _normalize_exe_name(raw_exe: str) -> str:
    """Return lowercased bare executable stem with trailing ``.exe`` removed."""
    name = Path(raw_exe).name.lower()
    return name[:-4] if name.endswith(".exe") else name


def _effective_allowed_executables(permissions: PermissionsConfig | None) -> frozenset[str]:
    """Return effective executable allowlist, always excluding shells."""
    raw = (
        permissions.allowed_executables if permissions is not None else DEFAULT_ALLOWED_EXECUTABLES
    )
    return frozenset(
        norm
        for item in raw
        if (norm := _normalize_exe_name(item))
        and norm not in _DISALLOWED_SHELLS
        and norm not in DISALLOWED_COMMAND_LAUNCHERS
    )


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
    env_limited: bool = False


def _is_unavailable_command_error(message: str) -> bool:
    """Return True when a command failed due to an unavailable backend or executable."""
    lower = message.lower()
    return (
        "isolation is unavailable" in lower
        or "is not installed in default docker image" in lower
        or "trusted executable not found on path" in lower
    )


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
    docker_image: str | None = None,
) -> ExecutionEnvironmentInfo:
    """Report active backend, allowlisted executables, and honest GUI status.

    Never claims GUI execution is verified solely because ``_tkinter`` is
    importable; reports ``"library_present_unverified"`` when the module exists
    on an authorized host backend.
    """
    effective_image = docker_image or permissions.docker_image
    effective_allowed = _effective_allowed_executables(permissions)
    if not permissions.allow_trusted_host_commands and docker_isolation_available():
        avail = (
            tuple(sorted(DOCKER_AVAILABLE_EXECUTABLES & effective_allowed))
            if effective_image == DEFAULT_DOCKER_IMAGE
            else ()
        )
        return ExecutionEnvironmentInfo(
            backend="docker",
            image=effective_image,
            available_executables=avail,
            gui_status="unavailable",
        )
    if permissions.allow_trusted_host_commands:
        candidates = sorted(effective_allowed | set(_COMMON_DEV_EXECUTABLES))
        found: list[str] = []
        for exe in candidates:
            try:
                _resolve_trusted_command_prefix(exe, workspace_root)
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


def _validate_command_array(
    command: list[str] | tuple[str, ...],
    *,
    allowed_executables: frozenset[str] | None = None,
    allow_dynamic_approved: bool = False,
) -> tuple[str, ...]:
    """Validate executable/argument array and reject shells or untrusted paths.

    When ``allow_dynamic_approved`` is True (only after explicit developer
    approval for the exact argument hash), non-allowlisted bare executable
    names may proceed to trusted PATH resolution.
    """
    if not command:
        raise CommandExecutionError("Command array must not be empty.")
    raw_exe = str(command[0])
    stem = _normalize_exe_name(raw_exe)
    if stem in _DISALLOWED_SHELLS or stem in DISALLOWED_COMMAND_LAUNCHERS:
        raise CommandExecutionError(
            f"Shell executable '{raw_exe}' is disallowed; pass a direct executable array."
        )
    has_path = any(sep in raw_exe for sep in ("/", "\\", ":"))
    if has_path and not _is_trusted_host_python(raw_exe):
        raise CommandExecutionError(
            f"Executable path '{raw_exe}' is disallowed; pass a bare allowlisted command name."
        )
    if not allow_dynamic_approved:
        allowlist = (
            allowed_executables
            if allowed_executables is not None
            else PERMITTED_VERIFICATION_EXECUTABLES
        )
        if stem not in allowlist:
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


def _resolve_trusted_command_prefix(raw_exe: str, workspace_root: Path) -> tuple[str, ...]:
    """Resolve an allowlisted command to native executable argv without shell shims.

    On Windows, known npm/TypeScript ``.cmd``/``.ps1`` shims are mapped to their
    verified ``node.exe <cli.js>`` entrypoint. Arbitrary script shims are rejected.
    """
    exe_path = _resolve_trusted_executable(raw_exe, workspace_root)
    suffix = Path(exe_path).suffix.lower()
    if suffix not in {".cmd", ".bat", ".ps1"}:
        return (exe_path,)
    stem = _normalize_exe_name(raw_exe)
    subpath = _WINDOWS_NODE_CLI_SUBPATHS.get(stem)
    if subpath is None:
        raise CommandExecutionError(
            f"Wrapper script '{Path(exe_path).name}' has no verified native entrypoint; "
            "refusing implicit shell execution."
        )
    canonical_root = workspace_root.resolve(strict=True)
    cli_script = Path(exe_path).parent.joinpath(*subpath)
    try:
        resolved_cli = cli_script.resolve(strict=True)
    except OSError as exc:
        raise CommandExecutionError(
            f"Verified CLI entrypoint missing for '{raw_exe}': {cli_script}"
        ) from exc
    if not resolved_cli.is_file() or resolved_cli.is_relative_to(canonical_root):
        raise CommandExecutionError(
            f"Refusing untrusted CLI entrypoint for '{raw_exe}': {cli_script}"
        )
    node_exe = _resolve_trusted_executable("node", workspace_root)
    return (node_exe, str(resolved_cli))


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


def _is_docker_env_limited(stderr: str) -> bool:
    """Return True when Docker stderr matches known headless/GUI library markers."""
    lower = stderr.lower()
    return any(marker in lower for marker in _HEADLESS_DOCKER_MARKERS)


def _annotate_docker_env_limitation(stderr: str, *, image: str) -> str:
    """Append a concise environment hint when headless Docker lacks GUI/system libs."""
    if _is_docker_env_limited(stderr):
        hint = (
            f"\n[env: headless Docker image '{image}' lacks GUI/system libraries; "
            "report entrypoint verification as BLOCKED instead of retrying package installs "
            "or claiming full completion]"
        )
        if "[env:" not in stderr:
            return stderr + hint
    return stderr


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    """Bound captured output preserving head and tail so summaries stay visible."""
    if len(text) <= max_chars:
        return text, False
    if max_chars < 64:
        return text[:max_chars], True
    omitted = len(text) - max_chars
    for _ in range(3):
        marker = f"\n... [truncated {omitted} chars] ...\n"
        usable = max_chars - len(marker)
        if usable < 2:
            return text[:max_chars], True
        head_len = int(usable * 0.4)
        tail_len = usable - head_len
        next_omitted = len(text) - head_len - tail_len
        if next_omitted == omitted:
            break
        omitted = next_omitted
    marker = f"\n... [truncated {omitted} chars] ...\n"
    head_len = int((max_chars - len(marker)) * 0.4)
    tail_len = max_chars - len(marker) - head_len
    return f"{text[:head_len]}{marker}{text[-tail_len:]}", True


async def _drain_stream_bounded(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
) -> tuple[str, bool]:
    """Incrementally read a pipe, retaining bounded head and rolling tail bytes."""
    if stream is None:
        return "", False
    head_max = max(1, int(max_bytes * 0.4))
    tail_max = max(1, max_bytes - head_max)
    head = bytearray()
    tail = bytearray()
    overflow = False
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            break
        if len(head) < head_max:
            take = min(len(chunk), head_max - len(head))
            head.extend(chunk[:take])
            chunk = chunk[take:]
        if chunk:
            if len(tail) + len(chunk) > tail_max:
                overflow = True
            tail.extend(chunk)
            if len(tail) > tail_max:
                del tail[: len(tail) - tail_max]
    if not overflow:
        return (head + tail).decode("utf-8", errors="replace"), False
    head_text = head.decode("utf-8", errors="replace")
    tail_text = tail.decode("utf-8", errors="replace")
    return f"{head_text}\n... [stream truncated] ...\n{tail_text}", True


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
    capture_max_bytes: int | None = None,
    raw_capture: dict[str, Any] | None = None,
) -> tuple[int | None, str, str, bool, bool]:
    """Run an async subprocess with incremental bounded pipe draining.

    Returns ``(exit_code, stdout, stderr, truncated, timed_out)``. When
    ``raw_capture`` is provided, stores bounded pre-truncation stream strings
    and overflow flags so callers can persist redacted retrievable output.
    """
    max_bytes = max(1, capture_max_bytes if capture_max_bytes is not None else max_output_chars * 4)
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
            if raw_capture is not None:
                raw_capture["stdout"] = raw_out
                raw_capture["stderr"] = raw_err
                raw_capture["stdout_overflow"] = out_over
                raw_capture["stderr_overflow"] = err_over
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

    if raw_capture is not None:
        raw_capture["stdout"] = raw_out
        raw_capture["stderr"] = raw_err
        raw_capture["stdout_overflow"] = out_over
        raw_capture["stderr_overflow"] = err_over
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

    validated_cmd = _validate_command_array(
        command,
        allowed_executables=_effective_allowed_executables(policy.config),
        allow_dynamic_approved=(developer_decision == "approve"),
    )
    cwd = _validate_cwd(workspace_root, relative_cwd)
    await _ensure_not_uncertain(receipts, tool_execution_id)

    prefix = _resolve_trusted_command_prefix(validated_cmd[0], workspace_root)
    resolved_cmd = (*prefix, *validated_cmd[1:])
    await receipts.transition_tool(tool_execution_id=tool_execution_id, new_status="running")

    raw_capture: dict[str, Any] = {}
    try:
        exit_code, stdout, stderr, truncated, timed_out = await _run_bounded_async_subprocess(
            resolved_cmd,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            max_output_chars=max_output_chars,
            capture_max_bytes=max(DEFAULT_CAPTURE_MAX_BYTES, max_output_chars * 4),
            raw_capture=raw_capture,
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
    full_out = redact_secrets(str(raw_capture.get("stdout", stdout)))
    full_err = redact_secrets(str(raw_capture.get("stderr", stderr)))
    out_overflow = bool(raw_capture.get("stdout_overflow", False))
    err_overflow = bool(raw_capture.get("stderr_overflow", False))
    if timed_out:
        msg = f"Command timed out after {timeout_seconds}s; side effects are uncertain."
        await receipts.transition_tool(
            tool_execution_id=tool_execution_id,
            new_status="uncertain",
            result={
                "stdout": full_out,
                "stderr": full_err,
                "truncated": truncated,
                "stdout_overflow": out_overflow,
                "stderr_overflow": err_overflow,
            },
            error=msg,
        )
        await _enforce_session_output_retention(receipts, tool_execution_id)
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
        result={
            "stdout": full_out,
            "stderr": full_err,
            "truncated": truncated,
            "stdout_overflow": out_overflow,
            "stderr_overflow": err_overflow,
        },
        exit_code=exit_code,
        error=None if status == "succeeded" else f"Exit code {exit_code}",
    )
    await _enforce_session_output_retention(receipts, tool_execution_id)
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
    validated_cmd = _validate_command_array(
        command,
        allowed_executables=_effective_allowed_executables(policy.config),
        allow_dynamic_approved=(developer_decision == "approve"),
    )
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
            raw_capture: dict[str, Any] = {}
            exit_code, stdout, stderr, truncated, timed_out = await _run_bounded_async_subprocess(
                docker_cmd,
                cwd=None,
                timeout_seconds=timeout_seconds,
                max_output_chars=max_output_chars,
                docker_stop=(docker_exe, container_name),
                capture_max_bytes=max(DEFAULT_CAPTURE_MAX_BYTES, max_output_chars * 4),
                raw_capture=raw_capture,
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
    env_limited = _is_docker_env_limited(stderr)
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
    full_out = redact_secrets(str(raw_capture.get("stdout", stdout)))
    full_err = _annotate_docker_env_limitation(
        redact_secrets(str(raw_capture.get("stderr", stderr))),
        image=image,
    )
    out_overflow = bool(raw_capture.get("stdout_overflow", False))
    err_overflow = bool(raw_capture.get("stderr_overflow", False))
    await receipts.transition_tool(
        tool_execution_id=tool_execution_id,
        new_status=status,
        result={
            "stdout": full_out,
            "stderr": full_err,
            "truncated": truncated,
            "isolated": True,
            "env_limited": env_limited,
            "stdout_overflow": out_overflow,
            "stderr_overflow": err_overflow,
        },
        exit_code=exit_code,
        error=None if status == "succeeded" else f"Exit code {exit_code}",
    )
    await _enforce_session_output_retention(receipts, tool_execution_id)
    return CommandResult(
        command=docker_cmd,
        cwd=canonical_root,
        status=status,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        truncated=truncated,
        env_limited=env_limited,
    )


class _RollingByteBuffer:
    """Bounded in-memory rolling-tail byte buffer for live background logs."""

    def __init__(self, max_bytes: int = DEFAULT_CAPTURE_MAX_BYTES) -> None:
        self.max_bytes = max(1, max_bytes)
        self._buf = bytearray()
        self.overflow = False

    def append(self, chunk: bytes) -> None:
        """Append bytes while retaining at most the trailing ``max_bytes``."""
        if not chunk:
            return
        if len(chunk) >= self.max_bytes:
            self._buf[:] = chunk[-self.max_bytes :]
            self.overflow = True
            return
        self._buf.extend(chunk)
        excess = len(self._buf) - self.max_bytes
        if excess > 0:
            del self._buf[:excess]
            self.overflow = True

    def snapshot_text(self) -> tuple[str, bool]:
        """Return decoded, secret-redacted retained text and overflow flag."""
        text = redact_secrets(self._buf.decode("utf-8", errors="replace"))
        return text, self.overflow


@dataclass
class _ManagedProcess:
    """In-process handle for one session- and workspace-owned background process."""

    process_id: str
    session_id: str
    workspace_id: str
    run_id: str
    backend: Literal["trusted_host", "docker"]
    command: tuple[str, ...]
    cwd: Path
    started_at: float
    lifetime_seconds: int
    receipts: ReceiptService
    proc: asyncio.subprocess.Process | None = None
    container_name: str | None = None
    docker_exe: str | None = None
    staging: tempfile.TemporaryDirectory[str] | None = None
    stdout_buf: _RollingByteBuffer = field(default_factory=_RollingByteBuffer)
    stderr_buf: _RollingByteBuffer = field(default_factory=_RollingByteBuffer)
    status: Literal["running", "succeeded", "failed", "cancelled", "uncertain"] = "running"
    exit_code: int | None = None
    error: str | None = None
    finalized: bool = False
    receipt_persisted: bool = False
    finalize_task: asyncio.Task[tuple[str, str, bool]] | None = None
    finalizing_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    drain_tasks: list[asyncio.Task[None]] = field(default_factory=list)
    watch_task: asyncio.Task[None] | None = None


_MANAGED_PROCESSES: dict[str, _ManagedProcess] = {}
_SESSION_START_RESERVATIONS: dict[tuple[str, str], int] = {}


def _get_owned_process(
    process_id: str,
    *,
    session_id: str,
    workspace_id: str,
) -> _ManagedProcess | None:
    """Return an active managed handle only if owned by ``(session_id, workspace_id)``."""
    handle = _MANAGED_PROCESSES.get(process_id)
    if handle is None or handle.finalized:
        return None
    if handle.session_id != session_id or handle.workspace_id != workspace_id:
        return None
    return handle


async def _stream_into_buffer(
    stream: asyncio.StreamReader | None,
    buf: _RollingByteBuffer,
) -> None:
    """Incrementally read ``stream`` into a bounded rolling buffer."""
    if stream is None:
        return
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            break
        buf.append(chunk)


async def _finalize_managed_process_inner(
    handle: _ManagedProcess,
    *,
    status: Literal["succeeded", "failed", "cancelled", "uncertain"],
    exit_code: int | None,
    error: str | None,
    terminate: bool,
) -> tuple[str, str, bool]:
    """Perform uninterruptible stop, drain, receipt persistence, and handle cleanup."""
    if handle.finalized:
        out, out_over = handle.stdout_buf.snapshot_text()
        err, err_over = handle.stderr_buf.snapshot_text()
        return out, err, (out_over or err_over)

    if terminate and handle.proc is not None and handle.proc.returncode is None:
        await _kill_process_tree(handle.proc)
        if handle.docker_exe is not None and handle.container_name is not None:
            await _stop_docker_container(handle.docker_exe, handle.container_name)
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(handle.proc.wait(), timeout=3.0)
    if handle.drain_tasks:
        try:
            await asyncio.wait_for(
                asyncio.gather(*handle.drain_tasks, return_exceptions=True),
                timeout=1.5,
            )
        except TimeoutError:
            for task in handle.drain_tasks:
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*handle.drain_tasks, return_exceptions=True)
    if exit_code is None and handle.proc is not None:
        exit_code = handle.proc.returncode
    out, out_over = handle.stdout_buf.snapshot_text()
    err, err_over = handle.stderr_buf.snapshot_text()
    persisted = False
    try:
        if not handle.receipt_persisted:
            handle.status = status
            handle.exit_code = exit_code
            handle.error = error
            await handle.receipts.transition_tool(
                tool_execution_id=handle.process_id,
                new_status=status,
                result={
                    "stdout": out,
                    "stderr": err,
                    "truncated": out_over or err_over,
                    "stdout_overflow": out_over,
                    "stderr_overflow": err_over,
                    "isolated": handle.backend == "docker",
                    "background": True,
                },
                exit_code=exit_code,
                error=error,
            )
            handle.receipt_persisted = True
        await _enforce_session_output_retention(handle.receipts, handle.process_id)
        persisted = True
    except Exception:
        # Keep the handle and captured logs so a later status/stop/cleanup can retry.
        persisted = False
    if persisted:
        handle.finalized = True
        if handle.staging is not None:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(handle.staging.cleanup)
            handle.staging = None
        _MANAGED_PROCESSES.pop(handle.process_id, None)
    return out, err, (out_over or err_over)


async def _finalize_managed_process(
    handle: _ManagedProcess,
    *,
    status: Literal["succeeded", "failed", "cancelled", "uncertain"],
    exit_code: int | None,
    error: str | None,
    terminate: bool,
) -> tuple[str, str, bool]:
    """Stop (if requested), persist redacted logs, and release handle without losing work."""
    async with handle.finalizing_lock:
        if handle.finalized:
            out, out_over = handle.stdout_buf.snapshot_text()
            err, err_over = handle.stderr_buf.snapshot_text()
            return out, err, (out_over or err_over)
        existing = handle.finalize_task
        if existing is None or existing.done():
            existing = asyncio.create_task(
                _finalize_managed_process_inner(
                    handle,
                    status=status,
                    exit_code=exit_code,
                    error=error,
                    terminate=terminate,
                )
            )
            handle.finalize_task = existing
        task = existing
    return await asyncio.shield(task)


async def _watch_managed_process(handle: _ManagedProcess) -> None:
    """Monitor natural exit or lifetime expiration for one managed process."""
    proc = handle.proc
    if proc is None:
        return
    try:
        rc = await asyncio.wait_for(proc.wait(), timeout=handle.lifetime_seconds)
        final_status: Literal["succeeded", "failed"] = "succeeded" if rc == 0 else "failed"
        await _finalize_managed_process(
            handle,
            status=final_status,
            exit_code=rc,
            error=None if rc == 0 else f"Exit code {rc}",
            terminate=False,
        )
    except TimeoutError:
        await _finalize_managed_process(
            handle,
            status="uncertain",
            exit_code=None,
            error=(
                f"Background process exceeded max lifetime "
                f"({handle.lifetime_seconds}s); terminated."
            ),
            terminate=True,
        )
    except asyncio.CancelledError:
        await _finalize_managed_process(
            handle,
            status="cancelled",
            exit_code=None,
            error="Background process watcher cancelled; terminated.",
            terminate=True,
        )
        raise


async def cleanup_session_background_processes(
    session_id: str,
    *,
    workspace_id: str | None = None,
    errors: list[str] | None = None,
) -> int:
    """Terminate and finalize all active background processes owned by a session.

    Returns the count of handles verified finalized. Unfinalized handles
    (e.g. receipt-write failures) remain registered for retry and are recorded
    in ``errors`` when provided.
    """
    targets = [
        h
        for h in list(_MANAGED_PROCESSES.values())
        if h.session_id == session_id
        and (workspace_id is None or h.workspace_id == workspace_id)
        and not h.finalized
    ]
    cleaned = 0
    for handle in targets:
        if handle.watch_task is not None and not handle.watch_task.done():
            handle.watch_task.cancel()
        await _finalize_managed_process(
            handle,
            status="cancelled",
            exit_code=None,
            error="Background process cleaned up on session cancellation/shutdown.",
            terminate=True,
        )
        if handle.finalized:
            cleaned += 1
        elif errors is not None:
            errors.append(
                f"Failed to finalize receipt for background process '{handle.process_id}'."
            )
    return cleaned


async def start_background_command(
    *,
    workspace_root: Path,
    command: list[str] | tuple[str, ...],
    relative_cwd: str = ".",
    tool_execution_id: str,
    session_id: str,
    workspace_id: str,
    run_id: str,
    mode: AgentMode,
    policy: PermissionPolicy,
    receipts: ReceiptService,
    expected_arguments_hash: str,
    arguments: dict[str, object],
    developer_decision: str | None,
    use_docker: bool,
    image: str = DEFAULT_DOCKER_IMAGE,
    lifetime_seconds: int = DEFAULT_MAX_BACKGROUND_LIFETIME_SECONDS,
    max_processes_per_session: int = DEFAULT_MAX_BACKGROUND_PROCESSES_PER_SESSION,
    capture_max_bytes: int = DEFAULT_CAPTURE_MAX_BYTES,
) -> _ManagedProcess:
    """Start one authorized managed background process (host or isolated Docker)."""
    policy.revalidate(
        mode=mode,
        tool_name="run_command",
        arguments=arguments,
        expected_arguments_hash=expected_arguments_hash,
        developer_decision=developer_decision,
    )
    slot_key = (session_id, workspace_id)
    active_count = sum(
        1
        for h in _MANAGED_PROCESSES.values()
        if not h.finalized and h.session_id == session_id and h.workspace_id == workspace_id
    )
    reserved = _SESSION_START_RESERVATIONS.get(slot_key, 0)
    if active_count + reserved >= max_processes_per_session:
        raise CommandExecutionError(
            f"Background process limit reached ({max_processes_per_session} active in session). "
            "Stop an existing process first."
        )
    _SESSION_START_RESERVATIONS[slot_key] = reserved + 1
    try:
        validated_cmd = _validate_command_array(
            command,
            allowed_executables=_effective_allowed_executables(policy.config),
            allow_dynamic_approved=(developer_decision == "approve"),
        )
        canonical_root = workspace_root.resolve(strict=True)
        cwd_host = _validate_cwd(canonical_root, relative_cwd)
        await _ensure_not_uncertain(receipts, tool_execution_id)

        backend: Literal["trusted_host", "docker"] = "trusted_host"
        staging: tempfile.TemporaryDirectory[str] | None = None
        container_name: str | None = None
        docker_exe: str | None = None

        if use_docker:
            if not await asyncio.to_thread(docker_isolation_available):
                raise CommandExecutionError(
                    "Docker isolation is unavailable; failing closed without host execution."
                )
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
            docker_exe = shutil.which("docker")
            assert docker_exe is not None
            container_name = f"coding-agent-{uuid.uuid4().hex[:12]}"
            rel_posix = cwd_host.relative_to(canonical_root).as_posix()
            container_cwd = "/workspace" if rel_posix == "." else f"/workspace/{rel_posix}"
            staging = await asyncio.to_thread(
                _stage_sanitized_workspace,
                canonical_root,
                deny_globs=policy.config.deny_globs,
                ignored_dirs=policy.ignored_dirs,
            )
            launch_cmd: tuple[str, ...] = (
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
            spawn_cwd: Path | None = None
            backend = "docker"
        else:
            if not policy.config.allow_trusted_host_commands:
                raise CommandExecutionError(
                    "Docker isolation is unavailable and trusted host execution is disabled. "
                    "Failing closed without executing command."
                )
            resolved_prefix = _resolve_trusted_command_prefix(validated_cmd[0], canonical_root)
            launch_cmd = (*resolved_prefix, *validated_cmd[1:])
            spawn_cwd = cwd_host

        await receipts.transition_tool(tool_execution_id=tool_execution_id, new_status="running")
        spawn_kwargs: dict[str, object] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if sys.platform == "win32"
            else {"start_new_session": True}
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *launch_cmd,
                cwd=str(spawn_cwd) if spawn_cwd is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,  # type: ignore[arg-type]
            )
        except OSError as exc:
            if staging is not None:
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(staging.cleanup)
            raise CommandExecutionError(f"Failed to start background process: {exc}") from exc

        handle = _ManagedProcess(
            process_id=tool_execution_id,
            session_id=session_id,
            workspace_id=workspace_id,
            run_id=run_id,
            backend=backend,
            command=launch_cmd,
            cwd=cwd_host,
            started_at=time.monotonic(),
            lifetime_seconds=max(1, lifetime_seconds),
            receipts=receipts,
            proc=proc,
            container_name=container_name,
            docker_exe=docker_exe,
            staging=staging,
            stdout_buf=_RollingByteBuffer(capture_max_bytes),
            stderr_buf=_RollingByteBuffer(capture_max_bytes),
        )
        handle.drain_tasks = [
            asyncio.create_task(_stream_into_buffer(proc.stdout, handle.stdout_buf)),
            asyncio.create_task(_stream_into_buffer(proc.stderr, handle.stderr_buf)),
        ]
        handle.watch_task = asyncio.create_task(_watch_managed_process(handle))
        _MANAGED_PROCESSES[tool_execution_id] = handle
        return handle
    finally:
        rem = _SESSION_START_RESERVATIONS.get(slot_key, 1) - 1
        if rem > 0:
            _SESSION_START_RESERVATIONS[slot_key] = rem
        else:
            _SESSION_START_RESERVATIONS.pop(slot_key, None)


async def _fetch_owned_receipt_row(
    receipts: ReceiptService,
    *,
    process_id: str,
    session_id: str,
    workspace_id: str,
) -> tuple[str, int | None, str | None, str | None] | None:
    """Return ``(status, exit_code, error, result_json)`` if owned by session/workspace."""
    cur = await receipts.db.connection.execute(
        "SELECT te.status, te.exit_code, te.error, te.result_json FROM tool_executions te "
        "JOIN runs r ON r.id = te.run_id "
        "JOIN sessions s ON s.id = r.session_id "
        "WHERE te.id = ? AND te.tool_name = 'run_command' "
        "AND r.session_id = ? AND s.workspace_id = ?",
        (process_id, session_id, workspace_id),
    )
    row = await cur.fetchone()
    if row is None:
        return None
    return (
        str(row[0]),
        int(row[1]) if row[1] is not None else None,
        str(row[2]) if row[2] is not None else None,
        str(row[3]) if row[3] is not None else None,
    )


async def get_background_process_status(
    *,
    process_id: str,
    session_id: str,
    workspace_id: str,
    receipts: ReceiptService,
) -> str:
    """Return status and bounded log preview for one owned managed process."""
    clean_id = process_id.strip()
    if not clean_id:
        return "ERROR: process_id must not be empty."
    handle = _get_owned_process(clean_id, session_id=session_id, workspace_id=workspace_id)
    if handle is not None:
        elapsed = round(time.monotonic() - handle.started_at, 2)
        out, out_over = handle.stdout_buf.snapshot_text()
        err, err_over = handle.stderr_buf.snapshot_text()
        out_prev, _ = _truncate(out, DEFAULT_MAX_OUTPUT_CHARS // 2)
        err_prev, _ = _truncate(err, DEFAULT_MAX_OUTPUT_CHARS // 2)
        pid = handle.proc.pid if handle.proc is not None else None
        return (
            f"status=running process_id={clean_id} pid={pid} elapsed_s={elapsed} "
            f"truncated={out_over or err_over} backend={handle.backend} env_limited=False\n"
            f"stdout:\n{out_prev}\nstderr:\n{err_prev}\n"
            f"[full_output: receipt_id={clean_id} stream=stdout|stderr "
            "— call read_tool_output to inspect live/full logs]"
        )
    row = await _fetch_owned_receipt_row(
        receipts, process_id=clean_id, session_id=session_id, workspace_id=workspace_id
    )
    if row is None:
        return "DENIED: Process not found or not accessible in this session."
    status, exit_code, error, raw_json = row
    truncated = False
    stdout = ""
    stderr = ""
    if raw_json:
        with contextlib.suppress(json.JSONDecodeError):
            payload = json.loads(raw_json)
            if isinstance(payload, dict):
                stdout, _ = _truncate(str(payload.get("stdout", "")), DEFAULT_MAX_OUTPUT_CHARS // 2)
                stderr, _ = _truncate(str(payload.get("stderr", "")), DEFAULT_MAX_OUTPUT_CHARS // 2)
                truncated = bool(payload.get("truncated", False) or payload.get("pruned", False))
    err_note = f" error={error}" if error else ""
    return (
        f"status={status} process_id={clean_id} exit_code={exit_code} "
        f"truncated={truncated} env_limited=False{err_note}\n"
        f"stdout:\n{stdout}\nstderr:\n{stderr}\n"
        f"[full_output: receipt_id={clean_id} stream=stdout|stderr]"
    )


async def stop_background_process(
    *,
    process_id: str,
    session_id: str,
    workspace_id: str,
    receipts: ReceiptService,
) -> str:
    """Stop one owned managed background process and persist its final receipt."""
    clean_id = process_id.strip()
    if not clean_id:
        return "ERROR: process_id must not be empty."
    handle = _get_owned_process(clean_id, session_id=session_id, workspace_id=workspace_id)
    if handle is not None:
        if handle.watch_task is not None and not handle.watch_task.done():
            handle.watch_task.cancel()
        out, err, trunc = await _finalize_managed_process(
            handle,
            status="cancelled",
            exit_code=None,
            error="Stopped by agent request.",
            terminate=True,
        )
        out_prev, _ = _truncate(out, DEFAULT_MAX_OUTPUT_CHARS // 2)
        err_prev, _ = _truncate(err, DEFAULT_MAX_OUTPUT_CHARS // 2)
        return (
            f"status={handle.status} process_id={clean_id} exit_code={handle.exit_code} "
            f"truncated={trunc} backend={handle.backend} env_limited=False\n"
            f"stdout:\n{out_prev}\nstderr:\n{err_prev}\n"
            f"[full_output: receipt_id={clean_id} stream=stdout|stderr]"
        )
    row = await _fetch_owned_receipt_row(
        receipts, process_id=clean_id, session_id=session_id, workspace_id=workspace_id
    )
    if row is None:
        return "DENIED: Process not found or not accessible in this session."
    status, exit_code, error, _ = row
    if status == "running":
        return (
            f"status=uncertain process_id={clean_id} exit_code={exit_code} "
            "truncated=False env_limited=False "
            "error=Process handle is unavailable in this runtime (stale after restart); "
            "no host PID was signaled."
        )
    err_note = f" error={error}" if error else ""
    return (
        f"status={status} process_id={clean_id} exit_code={exit_code} "
        f"truncated=False env_limited=False{err_note}\n"
        "(already exited; no signal sent)"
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
        runtime: ToolRuntime[Any],
        command: list[str] | None = None,
        relative_cwd: str = ".",
        action: CommandAction = "run",
        process_id: str = "",
    ) -> str:
        """Run a command or manage an owned background process (no shell strings).

        Actions: ``run`` (sync, default), ``start`` (background), ``status``, ``stop``.
        """
        ctx = runtime.context
        if action in {"status", "stop"}:
            check_ev = policy.evaluate(
                mode=ctx.mode,
                tool_name="run_command",
                arguments={"action": action, "process_id": process_id},
            )
            if check_ev.decision == "deny":
                return f"DENIED: {check_ev.reason}"
            if action == "status":
                return await get_background_process_status(
                    process_id=process_id,
                    session_id=ctx.session_id,
                    workspace_id=ctx.workspace_id,
                    receipts=receipts,
                )
            return await stop_background_process(
                process_id=process_id,
                session_id=ctx.session_id,
                workspace_id=ctx.workspace_id,
                receipts=receipts,
            )

        if not command:
            return f"ERROR: command array is required for action='{action}'."
        args: dict[str, object] = {
            "command": list(command),
            "relative_cwd": relative_cwd,
        }
        if action != "run":
            args["action"] = action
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

        use_docker = not permissions.allow_trusted_host_commands and await asyncio.to_thread(
            docker_isolation_available
        )
        if action == "start":
            try:
                handle = await start_background_command(
                    workspace_root=ctx.workspace_root,
                    command=command,
                    relative_cwd=relative_cwd,
                    tool_execution_id=op.id,
                    session_id=ctx.session_id,
                    workspace_id=ctx.workspace_id,
                    run_id=ctx.run_id,
                    mode=ctx.mode,
                    policy=policy,
                    receipts=receipts,
                    expected_arguments_hash=op.arguments_hash,
                    arguments=args,
                    developer_decision=dev_decision,
                    use_docker=use_docker,
                    image=permissions.docker_image,
                )
            except (PolicyPermissionError, CommandExecutionError) as exc:
                await receipts.transition_tool(
                    tool_execution_id=op.id, new_status="failed", error=str(exc)
                )
                if isinstance(exc, CommandExecutionError) and _is_unavailable_command_error(
                    str(exc)
                ):
                    return f"UNAVAILABLE: {exc}"
                return f"ERROR: {exc}"
            pid = handle.proc.pid if handle.proc is not None else None
            return (
                f"status=running process_id={handle.process_id} pid={pid} "
                f"truncated=False backend={handle.backend} env_limited=False\n"
                f"Started background process. Check readiness/logs with "
                f"run_command(action='status', process_id='{handle.process_id}') or "
                f"read_tool_output(receipt_id='{handle.process_id}', stream='stdout|stderr'). "
                f"Stop when done with run_command(action='stop', process_id='{handle.process_id}')."
            )

        backend_label = "trusted_host"
        try:
            if use_docker:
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
                    image=permissions.docker_image,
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
            if isinstance(exc, CommandExecutionError) and _is_unavailable_command_error(str(exc)):
                return f"UNAVAILABLE: {exc}"
            return f"ERROR: {exc}"

        ref_note = (
            f"\n[full_output: receipt_id={op.id} stream=stdout|stderr "
            "— call read_tool_output to inspect omitted lines]"
            if res.truncated
            else ""
        )
        return (
            f"status={res.status} exit_code={res.exit_code} "
            f"truncated={res.truncated} backend={backend_label} "
            f"env_limited={res.env_limited}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}{ref_note}"
        )

    return [run_command]


async def _enforce_session_output_retention(
    receipts: ReceiptService,
    tool_execution_id: str,
    *,
    max_session_bytes: int = DEFAULT_SESSION_RETAINED_OUTPUT_BYTES,
) -> int:
    """Prune oldest ``run_command`` stdout/stderr payloads beyond ``max_session_bytes``.

    Preserves receipt rows, statuses, exit codes, error text, and audit metadata.
    Returns the number of older receipts pruned.
    """
    cur = await receipts.db.connection.execute(
        "SELECT r.session_id FROM tool_executions te "
        "JOIN runs r ON r.id = te.run_id WHERE te.id = ?",
        (tool_execution_id,),
    )
    sess_row = await cur.fetchone()
    if sess_row is None:
        return 0
    session_id = str(sess_row[0])

    rows_cur = await receipts.db.connection.execute(
        "SELECT te.id, te.result_json FROM tool_executions te "
        "JOIN runs r ON r.id = te.run_id "
        "WHERE r.session_id = ? AND te.tool_name = 'run_command' "
        "AND te.result_json IS NOT NULL "
        "ORDER BY COALESCE(te.finished_at, te.created_at) DESC, te.rowid DESC",
        (session_id,),
    )
    rows = await rows_cur.fetchall()
    used_bytes = 0
    pruned = 0
    for idx, (rec_id, raw_json) in enumerate(rows):
        size = len(str(raw_json).encode("utf-8", errors="replace"))
        if idx == 0 or used_bytes + size <= max_session_bytes:
            used_bytes += size
            continue
        try:
            payload = json.loads(str(raw_json))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or payload.get("pruned"):
            continue
        if not payload.get("stdout") and not payload.get("stderr"):
            continue
        payload["stdout"] = ""
        payload["stderr"] = ""
        payload["stdout_overflow"] = True
        payload["stderr_overflow"] = True
        payload["pruned"] = True
        await receipts.db.connection.execute(
            "UPDATE tool_executions SET result_json = ? WHERE id = ?",
            (json.dumps(payload), str(rec_id)),
        )
        pruned += 1
    if pruned > 0:
        await receipts.db.connection.commit()
    return pruned


def build_read_tool_output_tool(*, receipts: ReceiptService) -> BaseTool:
    """Create the read-only ``read_tool_output`` tool backed by SQLite receipts."""

    @tool
    async def read_tool_output(
        receipt_id: str,
        runtime: ToolRuntime[Any],
        stream: Literal["stdout", "stderr"] = "stdout",
        offset: int = 0,
        limit: int = DEFAULT_READ_TOOL_OUTPUT_LIMIT,
    ) -> str:
        """Read a paginated slice of retained command output from a prior receipt."""
        clean_id = receipt_id.strip()
        if not clean_id:
            return "ERROR: receipt_id must not be empty."
        if stream not in {"stdout", "stderr"}:
            return "ERROR: stream must be 'stdout' or 'stderr'."
        if offset < 0:
            return "ERROR: offset must be >= 0."
        if limit < 1 or limit > MAX_READ_TOOL_OUTPUT_LIMIT:
            return f"ERROR: limit must be between 1 and {MAX_READ_TOOL_OUTPUT_LIMIT}."

        ctx = runtime.context
        live = _get_owned_process(
            clean_id,
            session_id=ctx.session_id,
            workspace_id=ctx.workspace_id,
        )
        if live is not None:
            buf = live.stdout_buf if stream == "stdout" else live.stderr_buf
            content, overflow = buf.snapshot_text()
            total_retained = len(content)
            sliced = content[offset : offset + limit]
            has_more = (offset + len(sliced)) < total_retained
            return (
                f"receipt_id={clean_id} stream={stream} offset={offset} "
                f"returned={len(sliced)} total_retained={total_retained} "
                f"has_more={has_more} discarded_beyond_capture={overflow} running=True\n"
                f"{sliced}"
            )
        cur = await receipts.db.connection.execute(
            "SELECT te.result_json FROM tool_executions te "
            "JOIN runs r ON r.id = te.run_id "
            "JOIN sessions s ON s.id = r.session_id "
            "WHERE te.id = ? AND te.tool_name = 'run_command' "
            "AND r.session_id = ? AND s.workspace_id = ?",
            (clean_id, ctx.session_id, ctx.workspace_id),
        )
        row = await cur.fetchone()
        if row is None or not row[0]:
            return "DENIED: Receipt not found or not accessible in this session."
        try:
            payload = json.loads(str(row[0]))
        except json.JSONDecodeError:
            return "ERROR: Stored receipt output is unreadable."
        if not isinstance(payload, dict):
            return "ERROR: Stored receipt output has unexpected format."

        if payload.get("pruned"):
            return (
                f"receipt_id={clean_id} stream={stream} offset={offset} "
                f"returned=0 total_retained=0 has_more=False discarded_beyond_capture=True\n"
                "[pruned: retained output removed by session retention policy]"
            )
        content = str(payload.get(stream, ""))
        overflow = bool(payload.get(f"{stream}_overflow", False))
        total_retained = len(content)
        sliced = content[offset : offset + limit]
        has_more = (offset + len(sliced)) < total_retained
        return (
            f"receipt_id={clean_id} stream={stream} offset={offset} "
            f"returned={len(sliced)} total_retained={total_retained} "
            f"has_more={has_more} discarded_beyond_capture={overflow}\n"
            f"{sliced}"
        )

    return read_tool_output
