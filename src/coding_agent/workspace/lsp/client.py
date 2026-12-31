"""Configurable multi-language LSP client using async stdio JSON-RPC.

Supports ``lsprotocol`` types, canonical file URI conversion, UTF-16 position
encoding, document version tracking, timeouts, and honest failure reporting
(never inventing diagnostics or symbol locations when a server is missing).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import lsprotocol.types as lsp

from coding_agent.config.schema import DEFAULT_DENY_GLOBS
from coding_agent.workspace.permissions import DEFAULT_IGNORED_DIRS, is_restricted_path

DEFAULT_LSP_TIMEOUT_SECONDS = 10.0


class LspError(RuntimeError):
    """Raised when an LSP request fails or returns an error response."""


class LspUnavailableError(LspError):
    """Raised when a configured language server is missing, untrusted, or stopped."""


@dataclass(frozen=True)
class LanguageServerSpec:
    """Trusted executable configuration for one programming language server."""

    language_id: str
    file_extensions: tuple[str, ...]
    command: tuple[str, ...]
    initialization_options: dict[str, Any] | None = None


DEFAULT_LANGUAGE_SERVERS: dict[str, LanguageServerSpec] = {
    "python": LanguageServerSpec(
        language_id="python",
        file_extensions=(".py", ".pyi"),
        command=("basedpyright-langserver", "--stdio"),
    ),
    "typescript": LanguageServerSpec(
        language_id="typescript",
        file_extensions=(".ts", ".tsx", ".js", ".jsx"),
        command=("typescript-language-server", "--stdio"),
    ),
    "java": LanguageServerSpec(
        language_id="java",
        file_extensions=(".java",),
        command=("jdtls",),
    ),
    "go": LanguageServerSpec(
        language_id="go",
        file_extensions=(".go",),
        command=("gopls",),
    ),
    "rust": LanguageServerSpec(
        language_id="rust",
        file_extensions=(".rs",),
        command=("rust-analyzer",),
    ),
}


def path_to_uri(path: Path) -> str:
    """Convert a local filesystem path into a canonical ``file://`` URI."""
    return path.resolve(strict=False).as_uri()


def uri_to_path(uri: str) -> Path:
    """Convert a ``file://`` URI back into a local filesystem ``Path``."""
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise LspError(f"Unsupported URI scheme: '{parsed.scheme}'.")
    return Path(url2pathname(unquote(parsed.path))).resolve(strict=False)


def char_offset_to_utf16(line_text: str, char_offset: int) -> int:
    """Convert a Python codepoint column offset into an LSP UTF-16 code-unit offset."""
    prefix = line_text[: max(0, char_offset)]
    return len(prefix.encode("utf-16-le")) // 2


class LspClient:
    """Minimal async JSON-RPC stdio client for one configured language server."""

    def __init__(
        self,
        *,
        spec: LanguageServerSpec,
        workspace_root: Path,
        timeout_seconds: float = DEFAULT_LSP_TIMEOUT_SECONDS,
        deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
        ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    ) -> None:
        """Configure the LSP client without spawning a subprocess yet."""
        self.spec = spec
        self.workspace_root = workspace_root.resolve(strict=True)
        self.timeout_seconds = timeout_seconds
        self.deny_globs = deny_globs
        self.ignored_dirs = ignored_dirs
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = 1
        self._doc_versions: dict[str, int] = {}
        self.diagnostics: dict[str, list[dict[str, Any]]] = {}
        self.diagnostic_versions: dict[str, int | None] = {}
        self.capabilities: dict[str, Any] = {}
        self.position_encoding: str = "utf-16"

    async def start(self) -> dict[str, Any]:
        """Spawn the trusted server executable and complete the LSP handshake."""
        exe = self.spec.command[0]
        resolved_exe = shutil.which(exe)
        if resolved_exe is None and Path(exe).is_file():
            resolved_exe = exe
        if resolved_exe is None:
            raise LspUnavailableError(
                f"Language server '{exe}' for '{self.spec.language_id}' is not installed on PATH."
            )
        # Check both the unresolved absolute path (blocks workspace venv symlinks
        # that load workspace pyvenv.cfg) and its symlink target, then launch that
        # exact absolute path so relative PATH entries cannot shift under cwd.
        abs_exe = Path(os.path.abspath(resolved_exe))
        candidates = (abs_exe, abs_exe.resolve(), *(parent.resolve() for parent in abs_exe.parents))
        if any(path.is_relative_to(self.workspace_root) for path in candidates):
            raise LspUnavailableError(
                f"Refusing to launch workspace-local language server '{exe}'."
            )

        self._proc = await asyncio.create_subprocess_exec(
            str(abs_exe),
            *self.spec.command[1:],
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=str(self.workspace_root),
        )
        self._reader_task = asyncio.create_task(self._read_loop())

        root_uri = path_to_uri(self.workspace_root)
        init_params: dict[str, Any] = {
            "processId": None,
            "rootUri": root_uri,
            "capabilities": {
                "general": {"positionEncodings": ["utf-16"]},
                "textDocument": {
                    "publishDiagnostics": {"relatedInformation": True},
                    "definition": {},
                    "references": {},
                },
            },
            "workspaceFolders": [{"uri": root_uri, "name": self.workspace_root.name}],
        }
        if self.spec.initialization_options is not None:
            init_params["initializationOptions"] = self.spec.initialization_options
        try:
            result = await self.request("initialize", init_params)
            self.capabilities = dict(result.get("capabilities", {}))
            encoding = self.capabilities.get("positionEncoding")
            if isinstance(encoding, str) and encoding:
                self.position_encoding = encoding
            await self.notify("initialized", {})
        except BaseException:
            await self.close()
            raise
        return self.capabilities

    async def close(self) -> None:
        """Send LSP shutdown/exit and terminate the server cleanly (idempotent)."""
        if self._proc is None:
            return
        try:
            if self._proc.returncode is None:
                try:
                    await asyncio.wait_for(self.request("shutdown", None), timeout=2.0)
                    await self.notify("exit", None)
                except (TimeoutError, LspError, OSError):
                    pass
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        self._proc.terminate()
                    try:
                        await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                    except TimeoutError:
                        with contextlib.suppress(ProcessLookupError, OSError):
                            self._proc.kill()
                        with contextlib.suppress(TimeoutError, OSError):
                            await asyncio.wait_for(self._proc.wait(), timeout=2.0)
        finally:
            if self._reader_task is not None:
                self._reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._reader_task
                self._reader_task = None
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(LspUnavailableError("LSP server closed."))
            self._pending.clear()
            self._proc = None

    async def __aenter__(self) -> LspClient:
        """Start the language server on context entry."""
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Stop the language server cleanly on context exit."""
        await self.close()

    async def _send_message(self, payload: dict[str, Any]) -> None:
        """Frame and send one JSON-RPC message over stdin."""
        if self._proc is None or self._proc.stdin is None:
            raise LspUnavailableError("LSP server is not running.")
        body = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self._proc.stdin.write(header + body)
        await self._proc.stdin.drain()

    async def _read_loop(self) -> None:
        """Read JSON-RPC responses, server requests, and diagnostics from stdout."""
        assert self._proc is not None and self._proc.stdout is not None
        reader = self._proc.stdout
        max_frame_bytes = 16 * 1024 * 1024
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if not line:
                        return
                    decoded = line.decode("ascii", errors="replace").strip()
                    if not decoded:
                        break
                    if ":" in decoded:
                        k, v = decoded.split(":", 1)
                        headers[k.strip().lower()] = v.strip()

                length_raw = headers.get("content-length")
                if length_raw is None:
                    continue
                try:
                    length = int(length_raw)
                except ValueError:
                    continue
                if length < 0 or length > max_frame_bytes:
                    raise LspError(f"Invalid LSP Content-Length header: {length_raw!r}")
                body = await reader.readexactly(length)
                message = json.loads(body.decode("utf-8"))
                if not isinstance(message, dict):
                    continue

                if "id" in message and "method" in message:
                    # Respond to server-initiated requests so the server never deadlocks.
                    with contextlib.suppress(LspUnavailableError, OSError):
                        await self._send_message(
                            {
                                "jsonrpc": "2.0",
                                "id": message["id"],
                                "error": {
                                    "code": -32601,
                                    "message": f"Method not supported: {message['method']}",
                                },
                            }
                        )
                elif "id" in message and message["id"] in self._pending:
                    req_id = int(message["id"])
                    fut = self._pending.pop(req_id)
                    if not fut.done():
                        fut.set_result(message)
                elif message.get("method") == "textDocument/publishDiagnostics":
                    params = message.get("params", {})
                    uri = params.get("uri")
                    if isinstance(uri, str):
                        norm_key = str(uri_to_path(uri)) if uri.startswith("file:") else uri
                        raw_version = params.get("version")
                        pub_version = (
                            raw_version
                            if isinstance(raw_version, int) and not isinstance(raw_version, bool)
                            else None
                        )
                        expected_version = self._doc_versions.get(uri)
                        if expected_version is None and uri.startswith("file:"):
                            expected_version = self._doc_versions.get(path_to_uri(Path(norm_key)))
                        if (
                            pub_version is not None
                            and expected_version is not None
                            and pub_version < expected_version
                        ):
                            continue
                        self.diagnostics[norm_key] = list(params.get("diagnostics", []))
                        self.diagnostic_versions[norm_key] = pub_version
        except (
            asyncio.IncompleteReadError,
            json.JSONDecodeError,
            UnicodeDecodeError,
            LspError,
            OSError,
        ) as exc:
            err = LspUnavailableError(f"LSP stream ended unexpectedly: {exc}")
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(err)
            self._pending.clear()
        finally:
            eof_err = LspUnavailableError("LSP server stream closed.")
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(eof_err)
            self._pending.clear()

    async def request(self, method: str, params: Any) -> Any:
        """Send a JSON-RPC request and wait with timeout for its matching response."""
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = future
        await self._send_message(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        )
        try:
            response = await asyncio.wait_for(future, timeout=self.timeout_seconds)
        except TimeoutError as exc:
            raise LspError(
                f"LSP request '{method}' timed out after {self.timeout_seconds}s."
            ) from exc
        finally:
            self._pending.pop(req_id, None)
        if "error" in response:
            raise LspError(f"LSP error for '{method}': {response['error']}")
        return response.get("result")

    async def notify(self, method: str, params: Any) -> None:
        """Send a JSON-RPC notification without expecting a response."""
        await self._send_message({"jsonrpc": "2.0", "method": method, "params": params})

    def _assert_allowed_file(self, file_path: Path) -> Path:
        """Validate workspace containment and deny/ignored rules before LSP requests."""
        resolved = file_path.resolve(strict=False)
        if not resolved.is_relative_to(self.workspace_root):
            raise LspError(f"LSP access outside workspace denied: '{file_path}'.")
        rel_posix = resolved.relative_to(self.workspace_root).as_posix()
        restricted = is_restricted_path(
            rel_posix, deny_globs=self.deny_globs, ignored_dirs=self.ignored_dirs
        )
        if restricted is not None:
            raise LspError(restricted)
        return resolved

    async def did_open(self, file_path: Path, text: str) -> str:
        """Notify the server that a workspace document was opened."""
        uri = path_to_uri(self._assert_allowed_file(file_path))
        self._doc_versions[uri] = 1
        await self.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": self.spec.language_id,
                    "version": 1,
                    "text": text,
                }
            },
        )
        return uri

    async def sync_document(self, file_path: Path, text: str) -> int:
        """Open an unopened document once, or send ``didChange`` for an open one."""
        uri = path_to_uri(self._assert_allowed_file(file_path))
        if uri not in self._doc_versions:
            await self.did_open(file_path, text)
            return 1
        return await self.did_change(file_path, text)

    async def did_change(self, file_path: Path, text: str) -> int:
        """Synchronize updated full document text and increment its LSP version."""
        uri = path_to_uri(self._assert_allowed_file(file_path))
        version = self._doc_versions.get(uri, 0) + 1
        self._doc_versions[uri] = version
        await self.notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": version},
                "contentChanges": [{"text": text}],
            },
        )
        return version

    async def find_definition(self, file_path: Path, *, line: int, character: int) -> Any:
        """Request ``textDocument/definition`` using ``lsprotocol`` position coordinates."""
        allowed = self._assert_allowed_file(file_path)
        pos = lsp.Position(line=line, character=character)
        return await self.request(
            "textDocument/definition",
            {
                "textDocument": {"uri": path_to_uri(allowed)},
                "position": {"line": pos.line, "character": pos.character},
            },
        )

    async def find_references(
        self,
        file_path: Path,
        *,
        line: int,
        character: int,
        include_declaration: bool = True,
    ) -> Any:
        """Request ``textDocument/references`` for a symbol at the given position."""
        allowed = self._assert_allowed_file(file_path)
        pos = lsp.Position(line=line, character=character)
        return await self.request(
            "textDocument/references",
            {
                "textDocument": {"uri": path_to_uri(allowed)},
                "position": {"line": pos.line, "character": pos.character},
                "context": {"includeDeclaration": include_declaration},
            },
        )

    def get_document_version(self, file_path: Path) -> int | None:
        """Return the latest synchronized document version for ``file_path``."""
        return self._doc_versions.get(path_to_uri(file_path.resolve(strict=False)))

    def get_diagnostic_version(self, file_path: Path) -> int | None:
        """Return the version reported with the cached diagnostics for ``file_path``."""
        return self.diagnostic_versions.get(str(file_path.resolve(strict=False)))

    def get_diagnostics(self, file_path: Path) -> list[dict[str, Any]]:
        """Return the latest diagnostics published for ``file_path``."""
        return list(self.diagnostics.get(str(file_path.resolve(strict=False)), []))


class LspClientManager:
    """Session-scoped pool reusing warm ``LspClient`` processes per language."""

    def __init__(self, *, timeout_seconds: float = DEFAULT_LSP_TIMEOUT_SECONDS) -> None:
        """Initialize an empty LSP client pool without spawning any server yet."""
        self.timeout_seconds = timeout_seconds
        self._clients: dict[tuple[Path, str], LspClient] = {}
        self._lock = asyncio.Lock()

    async def get_client(
        self,
        *,
        spec: LanguageServerSpec,
        workspace_root: Path,
        deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS,
        ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS,
    ) -> LspClient:
        """Return a warm running ``LspClient`` for ``(workspace_root, language_id)``."""
        canonical_root = workspace_root.resolve(strict=True)
        key = (canonical_root, spec.language_id)
        async with self._lock:
            existing = self._clients.get(key)
            if (
                existing is not None
                and existing._proc is not None
                and existing._proc.returncode is None
            ):
                return existing
            client = LspClient(
                spec=spec,
                workspace_root=canonical_root,
                timeout_seconds=self.timeout_seconds,
                deny_globs=deny_globs,
                ignored_dirs=ignored_dirs,
            )
            await client.start()
            self._clients[key] = client
            return client

    async def sync_changes(self, paths: list[Path]) -> None:
        """Forward workspace file changes to matching warm language-server clients."""
        async with self._lock:
            active = list(self._clients.items())
        for (root, _lang), client in active:
            for path in paths:
                if path.suffix.lower() not in client.spec.file_extensions:
                    continue
                if not path.resolve(strict=False).is_relative_to(root):
                    continue
                if not path.is_file():
                    continue
                with contextlib.suppress(LspError, OSError, UnicodeDecodeError):
                    text = path.read_text(encoding="utf-8")
                    await client.sync_document(path, text)

    async def aclose(self) -> None:
        """Close all managed warm LSP clients cleanly (idempotent)."""
        async with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            with contextlib.suppress(Exception):
                await client.close()
