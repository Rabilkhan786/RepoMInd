"""Fixed, validated read-only Git inspection (no arbitrary shell execution)."""

from __future__ import annotations

import difflib
import os
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from coding_agent.config.schema import DEFAULT_DENY_GLOBS, AgentMode
from coding_agent.storage.file_history import (
    FileAction,
    FileHistoryRecord,
    FileHistoryService,
    sha256_bytes,
)
from coding_agent.workspace.permissions import (
    DEFAULT_IGNORED_DIRS,
    PermissionPolicy,
    is_restricted_path,
)

DEFAULT_GIT_TIMEOUT_SECONDS = 10
DEFAULT_MAX_OUTPUT_CHARS = 50_000


class GitInspectionError(RuntimeError):
    """Raised when fixed read-only Git inspection fails safely."""


@dataclass(frozen=True)
class GitSnapshot:
    """Bounded result of one read-only Git inspection command."""

    command: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool


def _run_readonly_git(
    workspace_root: Path,
    args: tuple[str, ...],
    *,
    timeout_seconds: int = DEFAULT_GIT_TIMEOUT_SECONDS,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> GitSnapshot:
    """Execute a fixed read-only Git command with helpers and pagers disabled."""
    git_exe = shutil.which("git")
    if git_exe is None:
        raise GitInspectionError("Git executable is not available on PATH.")

    canonical_root = workspace_root.resolve(strict=True)
    cmd: tuple[str, ...] = (
        git_exe,
        "-c",
        "core.pager=cat",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "color.ui=false",
        *args,
    )
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(canonical_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitInspectionError(f"Git inspection timed out after {timeout_seconds}s.") from exc
    except OSError as exc:
        raise GitInspectionError(f"Could not execute Git inspection: {exc}") from exc

    stdout = completed.stdout
    stderr = completed.stderr
    truncated = False
    if len(stdout) > max_output_chars:
        stdout = stdout[:max_output_chars]
        truncated = True
    if len(stderr) > max_output_chars:
        stderr = stderr[:max_output_chars]
        truncated = True

    return GitSnapshot(
        command=cmd,
        exit_code=completed.returncode,
        stdout=stdout,
        stderr=stderr,
        truncated=truncated,
    )


def git_status(workspace_root: Path) -> GitSnapshot:
    """Return short branch-aware Git status without mutating the repository."""
    return _run_readonly_git(workspace_root, ("status", "--short", "--branch"))


def git_diff(workspace_root: Path, *, staged: bool = False) -> GitSnapshot:
    """Return bounded Git diff with external diff drivers and textconv disabled."""
    args: tuple[str, ...] = ("diff", "--no-ext-diff", "--no-textconv")
    if staged:
        args = (*args, "--cached")
    return _run_readonly_git(workspace_root, args)


class FileConflictError(RuntimeError):
    """Raised when disk state conflicts with expected pre-edit or rollback hash."""


@dataclass(frozen=True)
class MutationResult:
    """Verified outcome of one guarded file mutation or restoration."""

    history: FileHistoryRecord
    diff: str
    changed: bool


def unified_diff_text(
    before_bytes: bytes | None,
    after_bytes: bytes | None,
    relative_path: str,
) -> str:
    """Generate a unified diff between two byte snapshots preserving line endings."""
    before_lines = (
        before_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        if before_bytes is not None
        else []
    )
    after_lines = (
        after_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        if after_bytes is not None
        else []
    )
    diff_lines = difflib.unified_diff(
        before_lines,
        after_lines,
        fromfile=f"a/{relative_path}",
        tofile=f"b/{relative_path}",
    )
    return "".join(diff_lines)


def _resolve_target(
    workspace_root: Path,
    relative_path: str,
    *,
    deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
) -> tuple[Path, str]:
    """Validate canonical containment and deny/ignored rules for a mutation target."""
    canonical_root = workspace_root.resolve(strict=True)
    cleaned = relative_path.replace("\\", "/").lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise FileConflictError(f"Unsafe target path: '{relative_path}'.")
    target = (canonical_root / cleaned).resolve(strict=False)
    if not target.is_relative_to(canonical_root):
        raise FileConflictError(f"Target path escapes workspace: '{relative_path}'.")
    rel_posix = target.relative_to(canonical_root).as_posix()
    restricted = is_restricted_path(rel_posix, deny_globs=deny_globs, ignored_dirs=ignored_dirs)
    if restricted is not None:
        raise FileConflictError(restricted)
    return target, rel_posix


def _read_disk_bytes(target: Path) -> bytes | None:
    """Return exact raw file bytes if target exists, otherwise None."""
    if not target.exists():
        return None
    if target.is_dir():
        raise FileConflictError(f"Target path is a directory, not a file: '{target.name}'.")
    return target.read_bytes()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` atomically via a same-directory temp file and ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".coding-agent-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            os.chmod(tmp_path, stat.S_IMODE(target.stat().st_mode))
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


async def apply_guarded_write(
    *,
    workspace_root: Path,
    relative_path: str,
    new_content: str,
    tool_execution_id: str,
    mode: AgentMode,
    policy: PermissionPolicy,
    history: FileHistoryService,
    expected_arguments_hash: str,
    arguments: dict[str, object],
    developer_decision: str | None,
) -> MutationResult:
    """Create or overwrite a workspace file after policy, snapshot, and conflict checks."""
    policy.revalidate(
        mode=mode,
        tool_name="write_file",
        arguments=arguments,
        expected_arguments_hash=expected_arguments_hash,
        developer_decision=developer_decision,
    )
    target, canonical_rel = _resolve_target(
        workspace_root,
        relative_path,
        deny_globs=policy.config.deny_globs,
        ignored_dirs=policy.ignored_dirs,
    )
    before_bytes = _read_disk_bytes(target)
    after_bytes = new_content.encode("utf-8")
    action: FileAction = "create" if before_bytes is None else "edit"

    if before_bytes == after_bytes:
        record = await history.record_pending(
            tool_execution_id=tool_execution_id,
            relative_path=canonical_rel,
            action=action,
            before_bytes=before_bytes,
            expected_after_bytes=after_bytes,
        )
        applied = await history.mark_applied(
            record_id=record.id,
            after_hash=sha256_bytes(after_bytes),
        )
        return MutationResult(history=applied, diff="", changed=False)

    expected_before_hash = sha256_bytes(before_bytes) if before_bytes is not None else None
    pending = await history.record_pending(
        tool_execution_id=tool_execution_id,
        relative_path=canonical_rel,
        action=action,
        before_bytes=before_bytes,
        expected_after_bytes=after_bytes,
    )

    # Recheck immediately before touching disk to protect concurrent developer edits.
    recheck_bytes = _read_disk_bytes(target)
    recheck_hash = sha256_bytes(recheck_bytes) if recheck_bytes is not None else None
    if recheck_hash != expected_before_hash:
        await history.mark_status(record_id=pending.id, status="failed")
        raise FileConflictError(
            f"File '{canonical_rel}' changed on disk before write; refusing to overwrite."
        )

    _atomic_write_bytes(target, after_bytes)
    observed_hash = sha256_bytes(target.read_bytes())
    applied = await history.mark_applied(record_id=pending.id, after_hash=observed_hash)
    diff = unified_diff_text(before_bytes, after_bytes, canonical_rel)
    return MutationResult(history=applied, diff=diff, changed=True)


async def apply_guarded_edit(
    *,
    workspace_root: Path,
    relative_path: str,
    old_text: str,
    new_text: str,
    tool_execution_id: str,
    mode: AgentMode,
    policy: PermissionPolicy,
    history: FileHistoryService,
    expected_arguments_hash: str,
    arguments: dict[str, object],
    developer_decision: str | None,
    tool_name: str = "edit_file",
    replace_all: bool = False,
) -> MutationResult:
    """Apply a targeted edit (or ``apply_patch``) preserving encoding and line endings."""
    policy.revalidate(
        mode=mode,
        tool_name=tool_name,
        arguments=arguments,
        expected_arguments_hash=expected_arguments_hash,
        developer_decision=developer_decision,
    )
    target, canonical_rel = _resolve_target(
        workspace_root,
        relative_path,
        deny_globs=policy.config.deny_globs,
        ignored_dirs=policy.ignored_dirs,
    )
    before_bytes = _read_disk_bytes(target)
    if before_bytes is None:
        raise FileConflictError(f"Cannot edit missing file: '{canonical_rel}'.")

    try:
        original_text = before_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FileConflictError(f"Cannot edit non-UTF-8/binary file: '{canonical_rel}'.") from exc
    if old_text not in original_text:
        raise FileConflictError(f"Target snippet not found in '{canonical_rel}'.")

    updated_text = (
        original_text.replace(old_text, new_text)
        if replace_all
        else original_text.replace(old_text, new_text, 1)
    )
    after_bytes = updated_text.encode("utf-8")
    expected_before_hash = sha256_bytes(before_bytes)

    pending = await history.record_pending(
        tool_execution_id=tool_execution_id,
        relative_path=canonical_rel,
        action="edit",
        before_bytes=before_bytes,
        expected_after_bytes=after_bytes,
    )

    recheck_bytes = _read_disk_bytes(target)
    recheck_hash = sha256_bytes(recheck_bytes) if recheck_bytes is not None else None
    if recheck_hash != expected_before_hash:
        await history.mark_status(record_id=pending.id, status="failed")
        raise FileConflictError(
            f"File '{canonical_rel}' changed on disk before edit; preserving developer edits."
        )

    _atomic_write_bytes(target, after_bytes)
    observed_hash = sha256_bytes(target.read_bytes())
    applied = await history.mark_applied(record_id=pending.id, after_hash=observed_hash)
    diff = unified_diff_text(before_bytes, after_bytes, canonical_rel)
    return MutationResult(history=applied, diff=diff, changed=before_bytes != after_bytes)


async def restore_file_change(
    *,
    workspace_root: Path,
    original_history_id: str,
    restore_tool_execution_id: str,
    history: FileHistoryService,
    deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
) -> MutationResult:
    """Safely undo one applied agent file change if no conflicting edits exist."""
    original = await history.get_record(original_history_id)
    if original is None:
        raise FileConflictError(f"File history record '{original_history_id}' not found.")
    if original.status != "applied":
        raise FileConflictError(
            f"Cannot restore record in status '{original.status}'; only 'applied' changes qualify."
        )

    target, canonical_rel = _resolve_target(
        workspace_root,
        original.relative_path,
        deny_globs=deny_globs,
        ignored_dirs=ignored_dirs,
    )
    current_bytes = _read_disk_bytes(target)
    current_hash = sha256_bytes(current_bytes) if current_bytes is not None else None
    if current_hash != original.after_hash:
        raise FileConflictError(
            f"Rollback conflict on '{canonical_rel}': file changed after agent edit. "
            "Preserving current developer changes."
        )

    restore_target_bytes = original.before_content if original.before_exists else None
    pending = await history.record_pending(
        tool_execution_id=restore_tool_execution_id,
        relative_path=canonical_rel,
        action="restore",
        before_bytes=current_bytes,
        expected_after_bytes=restore_target_bytes,
        reverses_id=original.id,
    )

    # Recheck immediately before mutating disk to protect concurrent developer edits.
    recheck_bytes = _read_disk_bytes(target)
    recheck_hash = sha256_bytes(recheck_bytes) if recheck_bytes is not None else None
    if recheck_hash != original.after_hash:
        await history.mark_status(record_id=pending.id, status="failed")
        raise FileConflictError(
            f"Rollback conflict on '{canonical_rel}': file changed before restore. "
            "Preserving current developer changes."
        )

    if restore_target_bytes is None:
        if target.exists():
            target.unlink()
        observed_hash: str | None = None
    else:
        _atomic_write_bytes(target, restore_target_bytes)
        observed_hash = sha256_bytes(target.read_bytes())

    applied = await history.mark_applied(record_id=pending.id, after_hash=observed_hash)
    diff = unified_diff_text(current_bytes, restore_target_bytes, canonical_rel)
    return MutationResult(history=applied, diff=diff, changed=True)


def _extract_patch_paths(patch_text: str) -> list[str]:
    """Extract unique target file paths from unified-diff headers, skipping hunk bodies."""
    import re

    hunk_re = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
    paths: list[str] = []
    seen: set[str] = set()
    rem_old = 0
    rem_new = 0
    old_mode: str | None = None
    for line in patch_text.splitlines():
        if rem_old > 0 or rem_new > 0:
            if line.startswith("-"):
                rem_old = max(0, rem_old - 1)
            elif line.startswith("+"):
                rem_new = max(0, rem_new - 1)
            elif line.startswith(" ") or line == "":
                rem_old = max(0, rem_old - 1)
                rem_new = max(0, rem_new - 1)
            continue
        m_hunk = hunk_re.match(line)
        if m_hunk is not None:
            rem_old = int(m_hunk.group(1)) if m_hunk.group(1) is not None else 1
            rem_new = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
            continue
        if line.startswith("old mode "):
            old_mode = line.split("old mode ", 1)[1].strip()
            continue
        if line.startswith("new mode "):
            new_mode = line.split("new mode ", 1)[1].strip()
            if old_mode is not None and new_mode != old_mode:
                raise FileConflictError(
                    f"Unsupported file mode change in patch ({old_mode} -> {new_mode})."
                )
            old_mode = None
            continue
        if line.startswith(("diff --git ", "--- ", "+++ ")):
            if line.startswith("diff --git "):
                parts = line.split()
                candidates: tuple[str, ...]
                if len(parts) >= 4:
                    candidates = (parts[2], parts[3])
                else:
                    raise FileConflictError(f"Malformed diff header: '{line}'.")
            else:
                candidates = (line[4:].split("\t", 1)[0].strip(),)
            for raw in candidates:
                if raw in {"/dev/null", ""}:
                    continue
                if raw.startswith('"'):
                    raise FileConflictError(f"Quoted patch paths are disallowed: '{raw}'.")
                cleaned = raw[2:] if raw.startswith(("a/", "b/")) else raw
                cleaned = cleaned.replace("\\", "/")
                if cleaned not in seen:
                    seen.add(cleaned)
                    paths.append(cleaned)
    if not paths:
        raise FileConflictError("Patch contains no valid unified-diff file headers.")
    return paths


async def apply_guarded_patch(
    *,
    workspace_root: Path,
    patch_text: str,
    tool_execution_id: str,
    mode: AgentMode,
    policy: PermissionPolicy,
    history: FileHistoryService,
    expected_arguments_hash: str,
    arguments: dict[str, object],
    developer_decision: str | None,
) -> list[MutationResult]:
    """Validate and apply a multi-hunk/multi-file unified diff via ``git apply``.

    Stages affected files into a temporary directory to validate hunks and
    compute exact ``expected_after_bytes`` before recording pending history,
    rechecking disk hashes (TOCTOU guard), and writing atomically.
    """
    policy.revalidate(
        mode=mode,
        tool_name="apply_patch",
        arguments=arguments,
        expected_arguments_hash=expected_arguments_hash,
        developer_decision=developer_decision,
    )
    git_exe = shutil.which("git")
    if git_exe is None:
        raise FileConflictError("Git executable is required for unified-diff apply_patch.")

    rel_paths = _extract_patch_paths(patch_text)
    targets: list[tuple[Path, str]] = [
        _resolve_target(
            workspace_root,
            rel,
            deny_globs=policy.config.deny_globs,
            ignored_dirs=policy.ignored_dirs,
        )
        for rel in rel_paths
    ]
    before_map: dict[str, bytes | None] = {rel: _read_disk_bytes(target) for target, rel in targets}

    # Stage affected files into an isolated temp directory and run `git apply`.
    with tempfile.TemporaryDirectory(prefix="coding-agent-patch-") as tmp_dir:
        stage_root = Path(tmp_dir)
        for _target, rel in targets:
            data = before_map[rel]
            if data is not None:
                staged = stage_root / rel
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(data)

        subprocess.run(
            (git_exe, "init", "-q"),
            cwd=str(stage_root),
            capture_output=True,
            timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
            check=True,
            shell=False,
        )
        patch_bytes = patch_text.encode("utf-8")
        check = subprocess.run(
            (git_exe, "apply", "--check", "--whitespace=nowarn", "-"),
            input=patch_bytes,
            cwd=str(stage_root),
            capture_output=True,
            timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
            check=False,
            shell=False,
        )
        if check.returncode != 0:
            detail = check.stderr.decode("utf-8", errors="replace").strip()
            raise FileConflictError(
                f"Patch check failed: {detail or 'malformed or conflicting diff.'}"
            )

        applied_proc = subprocess.run(
            (git_exe, "apply", "--whitespace=nowarn", "-"),
            input=patch_bytes,
            cwd=str(stage_root),
            capture_output=True,
            timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
            check=False,
            shell=False,
        )
        if applied_proc.returncode != 0:
            detail = applied_proc.stderr.decode("utf-8", errors="replace").strip()
            raise FileConflictError(f"Patch application failed: {detail}")

        after_map: dict[str, bytes | None] = {
            rel: (stage_root / rel).read_bytes() if (stage_root / rel).exists() else None
            for _target, rel in targets
        }

    # Record pending history for every affected file BEFORE mutating workspace.
    pending_records: list[tuple[Path, str, FileHistoryRecord, bytes | None, bytes | None]] = []
    for target, rel in targets:
        b_bytes = before_map[rel]
        a_bytes = after_map[rel]
        action: FileAction = (
            "create" if b_bytes is None else ("delete" if a_bytes is None else "edit")
        )
        pending = await history.record_pending(
            tool_execution_id=tool_execution_id,
            relative_path=rel,
            action=action,
            before_bytes=b_bytes,
            expected_after_bytes=a_bytes,
        )
        pending_records.append((target, rel, pending, b_bytes, a_bytes))

    # TOCTOU recheck across all targets before writing any file.
    for target, rel, _pending, b_bytes, _a_bytes in pending_records:
        expected_hash = sha256_bytes(b_bytes) if b_bytes is not None else None
        current_bytes = _read_disk_bytes(target)
        current_hash = sha256_bytes(current_bytes) if current_bytes is not None else None
        if current_hash != expected_hash:
            for _t, _r, p_rec, _b, _a in pending_records:
                await history.mark_status(record_id=p_rec.id, status="failed")
            raise FileConflictError(
                f"File '{rel}' changed on disk before patch apply; preserving developer edits."
            )

    results: list[MutationResult] = []
    for idx, (target, rel, pending, b_bytes, a_bytes) in enumerate(pending_records):
        expected_hash = sha256_bytes(b_bytes) if b_bytes is not None else None
        now_bytes = _read_disk_bytes(target)
        now_hash = sha256_bytes(now_bytes) if now_bytes is not None else None
        if now_hash != expected_hash:
            for _t, _r, rem_pending, _b, _a in pending_records[idx:]:
                await history.mark_status(record_id=rem_pending.id, status="failed")
            raise FileConflictError(
                f"File '{rel}' changed on disk before patch write; preserving developer edits."
            )
        if a_bytes is None:
            if target.exists():
                target.unlink()
            observed_hash: str | None = None
        else:
            _atomic_write_bytes(target, a_bytes)
            observed_hash = sha256_bytes(target.read_bytes())
        applied = await history.mark_applied(record_id=pending.id, after_hash=observed_hash)
        diff = unified_diff_text(b_bytes, a_bytes, rel)
        results.append(MutationResult(history=applied, diff=diff, changed=b_bytes != a_bytes))
    return results
