"""Thin LangChain read-only LSP tools wrapping ``coding_agent.workspace.lsp.client``.

Exposes ``get_diagnostics``, ``find_definition``, and ``find_references`` with
workspace path containment, sensitive-file (``deny_globs``) enforcement,
optional ``PermissionPolicy`` checks, optional ``ReceiptService`` tracking,
UTF-16 column conversion, and honest failure reporting when a language server
is missing or errors.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from coding_agent.config.schema import DEFAULT_DENY_GLOBS, PermissionsConfig
from coding_agent.workspace.lsp.client import (
    DEFAULT_LANGUAGE_SERVERS,
    LanguageServerSpec,
    LspClient,
    LspClientManager,
    LspError,
    LspUnavailableError,
    char_offset_to_utf16,
)
from coding_agent.workspace.permissions import (
    DEFAULT_IGNORED_DIRS,
    PermissionPolicy,
    is_restricted_path,
)

if TYPE_CHECKING:
    from coding_agent.storage.receipts import ReceiptService, ToolExecutionRecord

_DEFAULT_POLL_INTERVAL_SECONDS = 0.05
_MAX_OUTPUT_CHARS = 16_000


def _format_json_bounded(payload: Any) -> str:
    """Serialize an LSP result to indented JSON with a strict character cap."""
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    if len(rendered) > _MAX_OUTPUT_CHARS:
        return f"{rendered[:_MAX_OUTPUT_CHARS]}\n... [truncated]"
    return rendered


def _resolve_server_spec(
    file_path: Path,
    language_servers: dict[str, LanguageServerSpec],
) -> LanguageServerSpec | None:
    """Return the first configured ``LanguageServerSpec`` matching ``file_path`` suffix."""
    suffix = file_path.suffix.lower()
    if not suffix:
        return None
    for spec in language_servers.values():
        if suffix in {ext.lower() for ext in spec.file_extensions}:
            return spec
    return None


def _validate_target_path(
    workspace_root: Path,
    relative_path: str,
    permissions: PermissionsConfig | None,
    *,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
) -> tuple[Path | None, Path | None, str | None, bool]:
    """Validate workspace containment, ``deny_globs``, and regular-file existence.

    Returns ``(canonical_root, target_path, error_message, is_denied)``.
    """
    raw_clean = relative_path.strip()
    if not raw_clean:
        return None, None, "ERROR: relative_path must not be empty.", False

    normalized = raw_clean.replace("\\", "/")
    if (
        ".." in PurePosixPath(normalized).parts
        or PurePosixPath(normalized).is_absolute()
        or Path(raw_clean).is_absolute()
    ):
        return (
            None,
            None,
            f"DENIED: Path traversal or absolute path denied: '{relative_path}'.",
            True,
        )

    try:
        canonical_root = workspace_root.resolve(strict=True)
    except OSError as exc:
        return None, None, f"ERROR: Workspace root is unavailable: {exc}", False

    candidate = (canonical_root / normalized).resolve(strict=False)
    if not candidate.is_relative_to(canonical_root):
        return (
            None,
            None,
            f"DENIED: Access outside workspace denied: '{relative_path}'.",
            True,
        )

    rel_posix = candidate.relative_to(canonical_root).as_posix()
    deny_globs = permissions.deny_globs if permissions is not None else DEFAULT_DENY_GLOBS
    restricted = is_restricted_path(rel_posix, deny_globs=deny_globs, ignored_dirs=ignored_dirs)
    if restricted is not None:
        return None, None, f"DENIED: {restricted}", True

    if not candidate.exists():
        return None, None, f"ERROR: File does not exist: '{rel_posix}'.", False
    if not candidate.is_file():
        return None, None, f"ERROR: Path is not a regular file: '{rel_posix}'.", False

    return canonical_root, candidate, None, False


def _to_utf16_column(text: str, line: int, character: int) -> int:
    """Convert a Python column offset to UTF-16 code units when ``line`` is in range."""
    lines = text.splitlines()
    if line < len(lines):
        return char_offset_to_utf16(lines[line], character)
    return character


async def _fail_receipt(
    receipts: ReceiptService | None,
    op: ToolExecutionRecord | None,
    *,
    message: str,
    denied: bool = False,
) -> str:
    """Record a denial or failure on an optional receipt and return ``message``."""
    if receipts is not None and op is not None:
        if denied:
            await receipts.record_decision(
                tool_execution_id=op.id,
                arguments_hash=op.arguments_hash,
                decision="deny",
                decision_source="policy",
                reason=message,
            )
            await receipts.transition_tool(
                tool_execution_id=op.id,
                new_status="denied",
                error=message,
            )
        else:
            await receipts.transition_tool(
                tool_execution_id=op.id,
                new_status="failed",
                error=message,
            )
    return message


async def _execute_lsp_tool(
    *,
    tool_name: str,
    relative_path: str,
    arguments: dict[str, Any],
    runtime: ToolRuntime[Any],
    language_servers: dict[str, LanguageServerSpec],
    permissions: PermissionsConfig | None,
    receipts: ReceiptService | None,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    position: tuple[int, int] | None,
    operation: Callable[[LspClient, Path, str], Awaitable[str]],
    client_manager: LspClientManager | None = None,
) -> str:
    """Run policy, receipt, path validation, LSP session lifecycle, and error mapping."""
    ctx = runtime.context
    op: ToolExecutionRecord | None = None
    if receipts is not None:
        tool_call_id = runtime.tool_call_id or f"{tool_name}-{uuid.uuid4().hex[:12]}"
        op = await receipts.record_proposal(
            run_id=ctx.run_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            arguments=arguments,
        )

    policy_reason: str | None = None
    if permissions is not None:
        evaluation = PermissionPolicy(permissions, ignored_dirs=ignored_dirs).evaluate(
            mode=ctx.mode,
            tool_name=tool_name,
            arguments=arguments,
        )
        if evaluation.decision == "deny":
            return await _fail_receipt(
                receipts,
                op,
                message=f"DENIED: {evaluation.reason}",
                denied=True,
            )
        policy_reason = evaluation.reason

    canonical_root, target, path_error, is_denied = _validate_target_path(
        ctx.workspace_root,
        relative_path,
        permissions,
        ignored_dirs=ignored_dirs,
    )
    if path_error is not None or canonical_root is None or target is None:
        return await _fail_receipt(
            receipts,
            op,
            message=path_error or "ERROR: Invalid target path.",
            denied=is_denied,
        )

    if position is not None and (position[0] < 0 or position[1] < 0):
        return await _fail_receipt(
            receipts,
            op,
            message="ERROR: line and character must be non-negative integers.",
        )

    spec = _resolve_server_spec(target, language_servers)
    if spec is None:
        ext = target.suffix or "<no extension>"
        return await _fail_receipt(
            receipts,
            op,
            message=f"UNAVAILABLE: No language server configured for '{ext}'.",
        )

    if receipts is not None and op is not None:
        if policy_reason is not None:
            await receipts.record_decision(
                tool_execution_id=op.id,
                arguments_hash=op.arguments_hash,
                decision="allow",
                decision_source="policy",
                reason=policy_reason,
            )
        await receipts.transition_tool(tool_execution_id=op.id, new_status="running")

    deny_globs = permissions.deny_globs if permissions is not None else DEFAULT_DENY_GLOBS
    try:
        text = target.read_text(encoding="utf-8")
        if client_manager is not None:
            client = await client_manager.get_client(
                spec=spec,
                workspace_root=canonical_root,
                deny_globs=deny_globs,
                ignored_dirs=ignored_dirs,
            )
            resolved_key = str(target.resolve(strict=False))
            client.diagnostics.pop(resolved_key, None)
            if hasattr(client, "diagnostic_versions"):
                client.diagnostic_versions.pop(resolved_key, None)
            await client.sync_document(target, text)
            output = await operation(client, target, text)
        else:
            async with LspClient(
                spec=spec,
                workspace_root=canonical_root,
                deny_globs=deny_globs,
                ignored_dirs=ignored_dirs,
            ) as client:
                await client.did_open(target, text)
                output = await operation(client, target, text)
    except LspUnavailableError as exc:
        return await _fail_receipt(receipts, op, message=f"UNAVAILABLE: {exc}")
    except (LspError, OSError, UnicodeDecodeError) as exc:
        return await _fail_receipt(receipts, op, message=f"ERROR: {exc}")

    if receipts is not None and op is not None:
        await receipts.transition_tool(
            tool_execution_id=op.id,
            new_status="succeeded",
            result=output,
        )
    return output


async def _await_diagnostics(
    client: LspClient,
    target: Path,
    *,
    relative_path: str,
    wait_seconds: float,
    expected_version: int | None = None,
) -> list[Any]:
    """Wait briefly for ``textDocument/publishDiagnostics`` matching ``expected_version``.

    Rejects versioned diagnostics older than ``expected_version``. Publications
    that omit the optional LSP ``version`` field are accepted without claiming
    freshness guarantees.
    """
    resolved_key = str(target.resolve(strict=False))
    deadline = asyncio.get_running_loop().time() + max(0.0, wait_seconds)
    version_map = getattr(client, "diagnostic_versions", None)
    while True:
        if resolved_key in client.diagnostics:
            if expected_version is None or not isinstance(version_map, dict):
                return client.get_diagnostics(target)
            pub_version = version_map.get(resolved_key)
            if pub_version is None or pub_version >= expected_version:
                return client.get_diagnostics(target)
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise LspError(
                f"No diagnostics published for '{relative_path}' within {wait_seconds}s."
            )
        await asyncio.sleep(min(_DEFAULT_POLL_INTERVAL_SECONDS, remaining))


async def collect_post_edit_diagnostics(
    *,
    workspace_root: Path,
    relative_paths: Sequence[str],
    client_manager: LspClientManager | None,
    language_servers: dict[str, LanguageServerSpec] | None = None,
    permissions: PermissionsConfig | None = None,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    diagnostics_wait_seconds: float = 0.5,
) -> str:
    """Sync modified workspace files with their configured LSP and return a bounded summary.

    Enforces workspace containment, ``deny_globs``, and ``ignored_dirs`` via
    ``_validate_target_path``. Errors or missing language servers are reported
    as short non-fatal notes so a saved edit is never falsely marked failed.
    """
    if client_manager is None or not relative_paths:
        return ""
    servers = language_servers if language_servers is not None else DEFAULT_LANGUAGE_SERVERS
    deny_globs = permissions.deny_globs if permissions is not None else DEFAULT_DENY_GLOBS
    sections: list[str] = []
    seen: set[str] = set()
    for raw_path in relative_paths:
        if raw_path in seen:
            continue
        seen.add(raw_path)
        canonical_root, target, path_error, _denied = _validate_target_path(
            workspace_root,
            raw_path,
            permissions,
            ignored_dirs=ignored_dirs,
        )
        if path_error is not None or canonical_root is None or target is None:
            continue
        spec = _resolve_server_spec(target, servers)
        if spec is None:
            continue
        try:
            text = target.read_text(encoding="utf-8")
            client = await client_manager.get_client(
                spec=spec,
                workspace_root=canonical_root,
                deny_globs=deny_globs,
                ignored_dirs=ignored_dirs,
            )
            resolved_key = str(target.resolve(strict=False))
            client.diagnostics.pop(resolved_key, None)
            version_map = getattr(client, "diagnostic_versions", None)
            if isinstance(version_map, dict):
                version_map.pop(resolved_key, None)
            sync_ver = await client.sync_document(target, text)
            expected_version = (
                sync_ver
                if isinstance(sync_ver, int)
                else (
                    client.get_document_version(target)
                    if hasattr(client, "get_document_version")
                    else None
                )
            )
            diags = await _await_diagnostics(
                client,
                target,
                relative_path=raw_path,
                wait_seconds=diagnostics_wait_seconds,
                expected_version=expected_version,
            )
            pub_version = version_map.get(resolved_key) if isinstance(version_map, dict) else None
            unversioned_note = (
                " (unversioned LSP response; freshness not guaranteed)"
                if expected_version is not None
                and isinstance(version_map, dict)
                and pub_version is None
                else ""
            )
        except LspUnavailableError as exc:
            sections.append(f"{raw_path}: LSP unavailable ({exc})")
            continue
        except (LspError, OSError, UnicodeDecodeError) as exc:
            sections.append(f"{raw_path}: LSP diagnostics unavailable ({exc})")
            continue
        if not diags:
            sections.append(f"{raw_path}: no issues reported.{unversioned_note}")
        else:
            sections.append(f"{raw_path}:{unversioned_note}\n{_format_json_bounded(diags)}")
    combined = "\n".join(sections)
    if len(combined) > _MAX_OUTPUT_CHARS:
        return f"{combined[:_MAX_OUTPUT_CHARS]}\n... [truncated]"
    return combined


def build_lsp_tools(
    *,
    language_servers: dict[str, LanguageServerSpec] | None = None,
    permissions: PermissionsConfig | None = None,
    receipts: ReceiptService | None = None,
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    diagnostics_wait_seconds: float = 0.25,
    client_manager: LspClientManager | None = None,
) -> list[BaseTool]:
    """Create read-only LangChain LSP tools backed by ``LspClient``.

    Args:
        language_servers: Optional mapping overriding ``DEFAULT_LANGUAGE_SERVERS``.
        permissions: Optional ``PermissionsConfig`` for policy and ``deny_globs`` checks.
        receipts: Optional ``ReceiptService`` for recording proposals and outcomes.
        diagnostics_wait_seconds: Maximum brief poll duration after ``didOpen``
            while waiting for ``textDocument/publishDiagnostics``.

    Returns:
        List containing ``get_diagnostics``, ``find_definition``, and
        ``find_references``.
    """
    servers = language_servers if language_servers is not None else DEFAULT_LANGUAGE_SERVERS
    wait_seconds = max(0.0, diagnostics_wait_seconds)

    @tool
    async def get_diagnostics(relative_path: str, runtime: ToolRuntime[Any]) -> str:
        """Open a workspace file in its configured language server and return diagnostics."""

        async def _op(client: LspClient, target: Path, _text: str) -> str:
            expected_version = (
                client.get_document_version(target)
                if hasattr(client, "get_document_version")
                else None
            )
            diags = await _await_diagnostics(
                client,
                target,
                relative_path=relative_path,
                wait_seconds=wait_seconds,
                expected_version=expected_version,
            )
            return _format_json_bounded(diags)

        return await _execute_lsp_tool(
            tool_name="get_diagnostics",
            relative_path=relative_path,
            arguments={"relative_path": relative_path},
            runtime=runtime,
            language_servers=servers,
            permissions=permissions,
            receipts=receipts,
            ignored_dirs=ignored_dirs,
            position=None,
            operation=_op,
            client_manager=client_manager,
        )

    @tool
    async def find_definition(
        relative_path: str,
        line: int,
        character: int,
        runtime: ToolRuntime[Any],
    ) -> str:
        """Find the definition location of the symbol at a 0-based line and character."""

        async def _op(client: LspClient, target: Path, text: str) -> str:
            utf16_col = _to_utf16_column(text, line, character)
            result = await client.find_definition(target, line=line, character=utf16_col)
            if not result:
                return "No definition found."
            return _format_json_bounded(result)

        return await _execute_lsp_tool(
            tool_name="find_definition",
            relative_path=relative_path,
            arguments={
                "relative_path": relative_path,
                "line": line,
                "character": character,
            },
            runtime=runtime,
            language_servers=servers,
            permissions=permissions,
            receipts=receipts,
            ignored_dirs=ignored_dirs,
            position=(line, character),
            operation=_op,
            client_manager=client_manager,
        )

    @tool
    async def find_references(
        relative_path: str,
        line: int,
        character: int,
        runtime: ToolRuntime[Any],
        include_declaration: bool = True,
    ) -> str:
        """Find all references to the symbol at a 0-based line and character."""

        async def _op(client: LspClient, target: Path, text: str) -> str:
            utf16_col = _to_utf16_column(text, line, character)
            result = await client.find_references(
                target,
                line=line,
                character=utf16_col,
                include_declaration=include_declaration,
            )
            if not result:
                return "No references found."
            return _format_json_bounded(result)

        return await _execute_lsp_tool(
            tool_name="find_references",
            relative_path=relative_path,
            arguments={
                "relative_path": relative_path,
                "line": line,
                "character": character,
                "include_declaration": include_declaration,
            },
            runtime=runtime,
            language_servers=servers,
            permissions=permissions,
            receipts=receipts,
            ignored_dirs=ignored_dirs,
            position=(line, character),
            operation=_op,
            client_manager=client_manager,
        )

    return [get_diagnostics, find_definition, find_references]
