"""Guarded workspace-rooted backend wrapping Deep Agents ``FilesystemBackend``.

Enforces canonical path containment, ignored-directory filtering, sensitive-file
exclusions (``deny_globs``), and read-only hard denial on mutations at the
backend boundary itself—even if invoked directly by middleware.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from langgraph.types import interrupt

from coding_agent.config.schema import DEFAULT_DENY_GLOBS, PermissionsConfig
from coding_agent.workspace.changes import (
    FileConflictError,
    apply_guarded_edit,
    apply_guarded_patch,
    apply_guarded_write,
)
from coding_agent.workspace.permissions import (
    DEFAULT_IGNORED_DIRS,
    PermissionPolicy,
    is_restricted_path,
    sanitize_arguments,
)
from coding_agent.workspace.permissions import (
    PermissionError as PolicyPermissionError,
)

if TYPE_CHECKING:
    from coding_agent.storage.file_history import FileHistoryService
    from coding_agent.storage.receipts import DecisionValue, ReceiptService, ToolExecutionRecord


def _normalize_virtual_path(raw_path: str) -> str:
    """Normalize a virtual workspace path into clean POSIX relative form."""
    cleaned = raw_path.replace("\\", "/").strip()
    if not cleaned or cleaned == "/":
        return ""
    return cleaned.lstrip("/")


def _matches_any_glob(rel_path: str, patterns: tuple[str, ...]) -> bool:
    """Return True if a workspace-relative POSIX path matches any deny pattern."""
    return is_restricted_path(rel_path, deny_globs=patterns, ignored_dirs=()) is not None


def _has_ignored_segment(rel_path: str, ignored_dirs: tuple[str, ...]) -> bool:
    """Return True if any path segment matches a configured ignored directory."""
    return is_restricted_path(rel_path, deny_globs=(), ignored_dirs=ignored_dirs) is not None


class GuardedWorkspaceBackend(BackendProtocol):
    """Enforces workspace isolation, secret blocking, and read-only mode."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
        ignored_dirs: tuple[str, ...] = (".git", ".venv", "__pycache__", "node_modules"),
        read_only: bool = True,
        max_read_bytes: int = 200_000,
    ) -> None:
        """Create a guarded backend rooted at the canonical ``workspace_root``."""
        self.workspace_root = workspace_root.resolve(strict=True)
        self.deny_globs = deny_globs
        self.ignored_dirs = ignored_dirs
        self.read_only = read_only
        self.max_read_bytes = max_read_bytes
        max_mb = max(1, (max_read_bytes + 999_999) // 1_000_000)
        self._inner = FilesystemBackend(
            root_dir=self.workspace_root,
            virtual_mode=True,
            max_file_size_mb=max_mb,
        )

    def _validate_path(
        self, raw_path: str, *, allow_root: bool = False
    ) -> tuple[str | None, str | None]:
        """Validate containment, ignored directories, and sensitive-file exclusions.

        Returns ``(relative_posix_path, None)`` on success or ``(None, error)``
        when access must be denied.
        """
        if raw_path is None:
            return None, "Invalid empty path."
        normalized_raw = raw_path.replace("\\", "/")
        if ".." in PurePosixPath(normalized_raw).parts:
            return None, f"Path traversal denied: '{raw_path}'."

        rel = _normalize_virtual_path(raw_path)
        if not rel:
            if allow_root:
                return "", None
            return None, "Root directory is not a readable file."

        candidate = (self.workspace_root / rel).resolve(strict=False)
        if not candidate.is_relative_to(self.workspace_root):
            return None, f"Access outside workspace denied: '{raw_path}'."

        canonical_rel = candidate.relative_to(self.workspace_root).as_posix()
        if _has_ignored_segment(canonical_rel, self.ignored_dirs):
            return None, f"Access to ignored directory denied: '{canonical_rel}'."
        if _matches_any_glob(canonical_rel, self.deny_globs):
            return None, f"Access to sensitive file denied by policy: '{canonical_rel}'."
        return canonical_rel, None

    def _is_hidden_rel_path(self, virtual_path: str) -> bool:
        """Return True if a listed/matched virtual path must be filtered out."""
        rel = _normalize_virtual_path(virtual_path)
        if not rel:
            return False
        return _has_ignored_segment(rel, self.ignored_dirs) or _matches_any_glob(
            rel, self.deny_globs
        )

    def ls(self, path: str) -> LsResult:
        """List directory entries while hiding ignored dirs and sensitive files."""
        rel, err = self._validate_path(path, allow_root=True)
        if err is not None:
            return LsResult(error=err, entries=None)
        result = self._inner.ls(f"/{rel}" if rel else "/")
        if result.error is not None or result.entries is None:
            return result
        filtered = [
            entry for entry in result.entries if not self._is_hidden_rel_path(entry["path"])
        ]
        return LsResult(error=None, entries=filtered)

    def _read_bounded_bytes(self, rel: str) -> tuple[bytes | None, str | None]:
        """Read at most ``max_read_bytes + 1`` directly from disk (no stat-to-read race)."""
        target = (self.workspace_root / rel).resolve(strict=False)
        if not target.is_file():
            return None, f"File not found: '{rel}'."
        try:
            with target.open("rb") as handle:
                raw = handle.read(self.max_read_bytes + 1)
        except OSError as exc:
            return None, f"Could not read '{rel}': {exc}"
        if len(raw) > self.max_read_bytes:
            return None, (f"Read denied: '{rel}' exceeds max_read_bytes ({self.max_read_bytes}).")
        return raw, None

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Read bounded lines directly from an allowed workspace file."""
        rel, err = self._validate_path(file_path, allow_root=False)
        if err is not None:
            return ReadResult(error=err, file_data=None)
        assert rel is not None
        raw, read_err = self._read_bounded_bytes(rel)
        if read_err is not None or raw is None:
            return ReadResult(error=read_err or "Read failed.", file_data=None)
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        start = max(0, offset)
        end = start + max(0, limit)
        content = "\n".join(lines[start:end])
        return ReadResult(
            error=None,
            file_data={"content": content, "encoding": "utf-8"},
        )

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Find files matching ``pattern`` while filtering ignored and sensitive paths."""
        base = path or "/"
        rel, err = self._validate_path(base, allow_root=True)
        if err is not None:
            return GlobResult(error=err, matches=None)
        result = self._inner.glob(pattern, path=f"/{rel}" if rel else "/")
        if result.error is not None or result.matches is None:
            return result
        filtered = [
            match for match in result.matches if not self._is_hidden_rel_path(match["path"])
        ]
        return GlobResult(
            error=None,
            matches=filtered,
            truncated=result.truncated,
            truncation_reason=result.truncation_reason,
        )

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        """Search workspace text while filtering matches from sensitive/ignored files."""
        base = path or "/"
        rel, err = self._validate_path(base, allow_root=True)
        if err is not None:
            return GrepResult(error=err, matches=None)
        max_inner_matches = 1_000
        inner_limit = (
            min(max(max_count * 10, 200), max_inner_matches)
            if max_count is not None
            else max_inner_matches
        )
        result = self._inner.grep(
            pattern,
            path=f"/{rel}" if rel else "/",
            glob=glob,
            max_count=inner_limit,
            ignore_case=ignore_case,
        )
        if result.error is not None or result.matches is None:
            return result
        filtered = [
            match for match in result.matches if not self._is_hidden_rel_path(match["path"])
        ]
        truncated = bool(result.truncated)
        if max_count is not None and len(filtered) > max_count:
            filtered = filtered[:max_count]
            truncated = True
        return GrepResult(error=None, matches=filtered, truncated=truncated)

    def write(self, file_path: str, content: str) -> WriteResult:
        """Deny writes in read-only mode; otherwise delegate after path validation."""
        if self.read_only:
            return WriteResult(error="Write denied: workspace backend is read-only.", path=None)
        rel, err = self._validate_path(file_path, allow_root=False)
        if err is not None:
            return WriteResult(error=err, path=None)
        return self._inner.write(f"/{rel}", content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        """Deny edits in read-only mode; otherwise delegate after path validation."""
        if self.read_only:
            return EditResult(error="Edit denied: workspace backend is read-only.", path=None)
        rel, err = self._validate_path(file_path, allow_root=False)
        if err is not None:
            return EditResult(error=err, path=None)
        return self._inner.edit(f"/{rel}", old_string, new_string, replace_all=replace_all)

    def delete(self, file_path: str) -> DeleteResult:
        """Deny deletes in read-only mode; otherwise delegate after path validation."""
        if self.read_only:
            return DeleteResult(error="Delete denied: workspace backend is read-only.")
        rel, err = self._validate_path(file_path, allow_root=False)
        if err is not None:
            return DeleteResult(error=err)
        return self._inner.delete(f"/{rel}")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Deny file uploads in read-only mode."""
        if self.read_only:
            return [
                FileUploadResponse(path=path, error="permission_denied") for path, _content in files
            ]
        responses: list[FileUploadResponse | None] = [None] * len(files)
        allowed: list[tuple[int, str, str, bytes]] = []
        for idx, (path, content) in enumerate(files):
            rel, err = self._validate_path(path, allow_root=False)
            if err is not None:
                responses[idx] = FileUploadResponse(path=path, error="permission_denied")
            else:
                allowed.append((idx, path, f"/{rel}", content))
        if allowed:
            inner_res = self._inner.upload_files(
                [(vpath, data) for _i, _orig, vpath, data in allowed]
            )
            for (idx, orig_path, _vpath, _data), res in zip(allowed, inner_res, strict=True):
                responses[idx] = FileUploadResponse(path=orig_path, error=res.error)
        return [r for r in responses if r is not None]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download allowed files while blocking escapes and sensitive paths."""
        responses: list[FileDownloadResponse] = []
        for path in paths:
            rel, err = self._validate_path(path, allow_root=False)
            if err is not None:
                responses.append(FileDownloadResponse(path=path, error="permission_denied"))
            else:
                assert rel is not None
                raw, read_err = self._read_bounded_bytes(rel)
                if read_err is not None or raw is None:
                    err_code = (
                        "file_too_large"
                        if read_err and "max_read_bytes" in read_err
                        else "file_not_found"
                    )
                    responses.append(FileDownloadResponse(path=path, error=err_code))
                    continue
                responses.append(FileDownloadResponse(path=path, content=raw, error=None))
        return responses


def build_workspace_backend(
    *,
    workspace_root: Path,
    deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
    ignored_dirs: tuple[str, ...] = (".git", ".venv", "__pycache__", "node_modules"),
    read_only: bool = True,
    max_read_bytes: int = 200_000,
    extra_routes: dict[str, Any] | None = None,
) -> CompositeBackend:
    """Compose guarded workspace storage with ``StateBackend`` for internal artifacts."""
    guarded = GuardedWorkspaceBackend(
        workspace_root=workspace_root,
        deny_globs=deny_globs,
        ignored_dirs=ignored_dirs,
        read_only=read_only,
        max_read_bytes=max_read_bytes,
    )
    routes: dict[str, Any] = {"/artifacts/": StateBackend()}
    if extra_routes:
        routes.update(extra_routes)
    return CompositeBackend(default=guarded, routes=routes, artifacts_root="/artifacts/")


async def _authorize_mutation(
    *,
    policy: PermissionPolicy,
    receipts: ReceiptService,
    runtime: ToolRuntime[Any],
    tool_name: str,
    fallback_prefix: str,
    relative_path: str,
    arguments: dict[str, object],
) -> tuple[ToolExecutionRecord, str | None, str | None]:
    """Evaluate policy, record a proposal receipt, and handle deny/ask interrupts.

    Parameters
    ----------
    policy:
        Deterministic permission policy evaluator bound to ``PermissionsConfig``.
    receipts:
        Durable SQLite receipt service for tool proposals and decisions.
    runtime:
        LangChain tool runtime supplying trusted ``context`` and ``tool_call_id``.
    tool_name:
        Canonical tool capability name (``write_file``, ``edit_file``, ``apply_patch``).
    fallback_prefix:
        Prefix used for a generated fallback ``tool_call_id`` when missing.
    relative_path:
        Workspace-relative target file path included in rejection messages.
    arguments:
        Exact argument dict used for fingerprinting, sanitization, and policy checks.

    Returns
    -------
    tuple[ToolExecutionRecord, str | None, str | None]
        ``(receipt, developer_decision, blocked_message)``. When
        ``blocked_message`` is not ``None``, the caller must not mutate disk
        and should return that message directly.
    """
    ctx = runtime.context
    ev = policy.evaluate(mode=ctx.mode, tool_name=tool_name, arguments=arguments)
    op = await receipts.record_proposal(
        run_id=ctx.run_id,
        tool_call_id=runtime.tool_call_id or f"{fallback_prefix}-{uuid.uuid4().hex[:12]}",
        tool_name=tool_name,
        arguments=arguments,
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
        return op, None, f"DENIED: {ev.reason}"

    dev_decision: DecisionValue | None = None
    if ev.decision == "ask":
        await receipts.transition_tool(tool_execution_id=op.id, new_status="waiting_approval")
        raw = interrupt(
            {
                "type": "waiting_approval",
                "tool": tool_name,
                "arguments": sanitize_arguments(arguments),
                "arguments_hash": op.arguments_hash,
            }
        )
        dev_decision = "approve" if str(raw).strip().lower() == "approve" else "reject"
        await receipts.record_decision(
            tool_execution_id=op.id,
            arguments_hash=op.arguments_hash,
            decision=dev_decision,
            decision_source="developer",
        )
        if dev_decision != "approve":
            await receipts.transition_tool(tool_execution_id=op.id, new_status="denied")
            return (
                op,
                dev_decision,
                f"REJECTED by developer: {tool_name} '{relative_path}' was not executed.",
            )

    return op, dev_decision, None


def build_filesystem_tools(
    *,
    permissions: PermissionsConfig,
    receipts: ReceiptService,
    history: FileHistoryService,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    post_edit_hook: Callable[[Path, Sequence[str]], Awaitable[str]] | None = None,
) -> list[BaseTool]:
    """Create guarded filesystem mutation tools with receipts and approval interrupts.

    Returns the ``write_file``, ``edit_file``, and ``apply_patch`` tools using
    ``ToolRuntime[Any]`` so the workspace layer stays decoupled from
    ``coding_agent.agent``. Every mutation runs deterministic policy evaluation,
    records a proposal receipt bound to ``arguments_hash``, pauses on ``ask``
    decisions via LangGraph ``interrupt()``, revalidates policy before touching
    disk, records before/after snapshots in ``FileHistoryService``, and returns
    a unified diff or explicit denial/error text.
    """
    policy = PermissionPolicy(permissions, ignored_dirs=ignored_dirs)

    async def _append_post_edit(
        workspace_root: Path,
        changed_paths: Sequence[str],
        body: str,
    ) -> str:
        if post_edit_hook is None or not changed_paths:
            return body
        diag_summary = await post_edit_hook(workspace_root, changed_paths)
        if not diag_summary:
            return body
        return f"{body}\n\n--- Automatic LSP Diagnostics ---\n{diag_summary}"

    @tool
    async def write_file(
        relative_path: str,
        content: str,
        runtime: ToolRuntime[Any],
    ) -> str:
        """Create or overwrite a workspace file after policy check and approval."""
        ctx = runtime.context
        args: dict[str, object] = {"relative_path": relative_path, "content": content}
        op, dev_decision, blocked = await _authorize_mutation(
            policy=policy,
            receipts=receipts,
            runtime=runtime,
            tool_name="write_file",
            fallback_prefix="write",
            relative_path=relative_path,
            arguments=args,
        )
        if blocked is not None:
            return blocked

        try:
            res = await apply_guarded_write(
                workspace_root=ctx.workspace_root,
                relative_path=relative_path,
                new_content=content,
                tool_execution_id=op.id,
                mode=ctx.mode,
                policy=policy,
                history=history,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision=dev_decision,
            )
        except (PolicyPermissionError, FileConflictError, OSError, UnicodeDecodeError) as exc:
            await receipts.transition_tool(
                tool_execution_id=op.id, new_status="failed", error=str(exc)
            )
            return f"ERROR: {exc}"

        await receipts.transition_tool(
            tool_execution_id=op.id,
            new_status="succeeded",
            result={"path": relative_path, "changed": res.changed},
        )
        body = res.diff or f"No changes needed for '{relative_path}'."
        if res.changed:
            return await _append_post_edit(ctx.workspace_root, [relative_path], body)
        return body

    @tool
    async def edit_file(
        relative_path: str,
        old_text: str,
        new_text: str,
        runtime: ToolRuntime[Any],
    ) -> str:
        """Apply a targeted replacement inside a workspace file with approval."""
        ctx = runtime.context
        args: dict[str, object] = {
            "relative_path": relative_path,
            "old_text": old_text,
            "new_text": new_text,
        }
        op, dev_decision, blocked = await _authorize_mutation(
            policy=policy,
            receipts=receipts,
            runtime=runtime,
            tool_name="edit_file",
            fallback_prefix="edit",
            relative_path=relative_path,
            arguments=args,
        )
        if blocked is not None:
            return blocked

        try:
            res = await apply_guarded_edit(
                workspace_root=ctx.workspace_root,
                relative_path=relative_path,
                old_text=old_text,
                new_text=new_text,
                tool_execution_id=op.id,
                mode=ctx.mode,
                policy=policy,
                history=history,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision=dev_decision,
            )
        except (PolicyPermissionError, FileConflictError, OSError, UnicodeDecodeError) as exc:
            await receipts.transition_tool(
                tool_execution_id=op.id, new_status="failed", error=str(exc)
            )
            return f"ERROR: {exc}"

        await receipts.transition_tool(
            tool_execution_id=op.id,
            new_status="succeeded",
            result={"path": relative_path, "changed": res.changed},
        )
        body = res.diff or f"No changes needed for '{relative_path}'."
        if res.changed:
            return await _append_post_edit(ctx.workspace_root, [relative_path], body)
        return body

    @tool
    async def apply_patch(patch: str, runtime: ToolRuntime[Any]) -> str:
        """Apply a validated multi-hunk/multi-file unified diff with approval."""
        ctx = runtime.context
        args: dict[str, object] = {"patch": patch}
        op, dev_decision, blocked = await _authorize_mutation(
            policy=policy,
            receipts=receipts,
            runtime=runtime,
            tool_name="apply_patch",
            fallback_prefix="patch",
            relative_path="patch",
            arguments=args,
        )
        if blocked is not None:
            return blocked

        try:
            results = await apply_guarded_patch(
                workspace_root=ctx.workspace_root,
                patch_text=patch,
                tool_execution_id=op.id,
                mode=ctx.mode,
                policy=policy,
                history=history,
                expected_arguments_hash=op.arguments_hash,
                arguments=args,
                developer_decision=dev_decision,
            )
        except (PolicyPermissionError, FileConflictError, OSError, UnicodeDecodeError) as exc:
            await receipts.transition_tool(
                tool_execution_id=op.id, new_status="failed", error=str(exc)
            )
            return f"ERROR: {exc}"

        await receipts.transition_tool(
            tool_execution_id=op.id,
            new_status="succeeded",
            result={
                "files": [r.history.relative_path for r in results],
                "changed": any(r.changed for r in results),
            },
        )
        combined = "".join(r.diff for r in results if r.diff)
        body = combined or "No changes needed for patch."
        changed_paths = [r.history.relative_path for r in results if r.changed]
        if changed_paths:
            return await _append_post_edit(ctx.workspace_root, changed_paths, body)
        return body

    return [write_file, edit_file, apply_patch]
