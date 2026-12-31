"""Focused Phase 9 tests for multi-language LSP client and file watcher."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from coding_agent.workspace.lsp import (
    DEFAULT_LANGUAGE_SERVERS,
    LanguageServerSpec,
    LspClient,
    LspUnavailableError,
    WorkspaceWatcher,
    char_offset_to_utf16,
    path_to_uri,
    uri_to_path,
)

FAKE_LSP_SERVER = r"""
import json, sys

def send(msg):
    data = json.dumps(msg).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data)
    sys.stdout.buffer.flush()

def read():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        text = line.decode("ascii").strip()
        if not text:
            break
        k, v = text.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    n = int(headers["content-length"])
    return json.loads(sys.stdin.buffer.read(n).decode("utf-8"))

while True:
    msg = read()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        caps = {"positionEncoding": "utf-16", "definitionProvider": True}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": caps}})
    elif method == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        params = {"uri": uri, "diagnostics": [{"message": "Unused var", "severity": 2}]}
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": params})
    elif method == "textDocument/didChange":
        uri = msg["params"]["textDocument"]["uri"]
        params = {"uri": uri, "diagnostics": []}
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": params})
    elif method == "textDocument/definition":
        uri = msg["params"]["textDocument"]["uri"]
        rng = {"start": {"line": 0, "character": 4}, "end": {"line": 0, "character": 8}}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": [{"uri": uri, "range": rng}]})
    elif method == "textDocument/references":
        uri = msg["params"]["textDocument"]["uri"]
        rng = {"start": {"line": 2, "character": 0}, "end": {"line": 2, "character": 4}}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": [{"uri": uri, "range": rng}]})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif method == "exit":
        break
"""


def test_uri_utf16_and_registry_defaults(tmp_path: Path) -> None:
    """Confirm URI round-trip, UTF-16 offset calculation, and multi-language registry."""
    sample = tmp_path / "hello.py"
    sample.write_text("x = 1\n", encoding="utf-8")
    assert uri_to_path(path_to_uri(sample)) == sample.resolve()

    # Non-BMP emoji occupies 2 UTF-16 code units, not 1 Python char.
    assert char_offset_to_utf16("a😀b", 2) == 3
    assert {"python", "typescript", "java", "go", "rust"}.issubset(DEFAULT_LANGUAGE_SERVERS)


@pytest.mark.asyncio
async def test_missing_server_reports_unavailable_without_fabricating(tmp_path: Path) -> None:
    """Raise LspUnavailableError when a configured language server is not installed."""
    spec = LanguageServerSpec(
        language_id="python",
        file_extensions=(".py",),
        command=("definitely-not-installed-lsp-server", "--stdio"),
    )
    client = LspClient(spec=spec, workspace_root=tmp_path)
    with pytest.raises(LspUnavailableError, match="not installed on PATH"):
        await client.start()


@pytest.mark.asyncio
async def test_lsp_lifecycle_navigation_diagnostics_and_sync(tmp_path: Path) -> None:
    """Exercise initialize, didOpen, definition, references, diagnostics, didChange, shutdown."""
    server_script = tmp_path / "fake_lsp.py"
    server_script.write_text(FAKE_LSP_SERVER, encoding="utf-8")
    target = tmp_path / "demo.py"
    target.write_text("def greet():\n    return 1\n\ngreet()\n", encoding="utf-8")

    spec = LanguageServerSpec(
        language_id="python",
        file_extensions=(".py",),
        command=(sys.executable, str(server_script)),
    )
    async with LspClient(spec=spec, workspace_root=tmp_path) as client:
        assert client.position_encoding == "utf-16"
        await client.did_open(target, target.read_text(encoding="utf-8"))
        await asyncio.sleep(0.1)

        diags = client.get_diagnostics(target)
        assert len(diags) == 1 and diags[0]["message"] == "Unused var"

        defn = await client.find_definition(target, line=3, character=0)
        assert isinstance(defn, list) and defn[0]["range"]["start"]["line"] == 0

        refs = await client.find_references(target, line=0, character=4)
        assert isinstance(refs, list) and refs[0]["range"]["start"]["line"] == 2

        version = await client.did_change(target, "def greet():\n    return 2\n")
        assert version == 2
        await asyncio.sleep(0.1)
        assert client.get_diagnostics(target) == []


@pytest.mark.asyncio
async def test_workspace_watcher_detects_changes_and_stops_cleanly(tmp_path: Path) -> None:
    """Verify debounced watchfiles delivery and clean shutdown without leaked tasks."""
    seen: list[Path] = []
    event = asyncio.Event()

    async def _on_changes(paths: list[Path]) -> None:
        seen.extend(paths)
        event.set()

    watcher = WorkspaceWatcher(workspace_root=tmp_path, on_changes=_on_changes, debounce_ms=100)
    await watcher.start()
    await asyncio.sleep(0.25)
    try:
        sample = tmp_path / "watched.py"
        sample.write_text("x = 1\n", encoding="utf-8")
        await asyncio.wait_for(event.wait(), timeout=3.0)
        assert any(p.name == "watched.py" for p in seen)
    finally:
        await watcher.stop()
    assert watcher._task is None


@pytest.mark.asyncio
async def test_agent_invokes_lsp_tool_wrappers_and_handles_failures(tmp_path: Path) -> None:
    """Invoke get_diagnostics, find_definition, and find_references via create_agent."""
    from collections.abc import Iterator
    from typing import Any

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from coding_agent.agent import build_coder_agent, run_agent_turn
    from coding_agent.config.schema import AgentLimitsConfig, PermissionsConfig
    from coding_agent.storage import (
        ApplicationDatabase,
        MessageService,
        SessionService,
        init_checkpoint_db_path,
    )
    from coding_agent.storage.receipts import ReceiptService

    class _Scripted(BaseChatModel):
        responses: list[AIMessage]
        idx: int = 0

        @property
        def _llm_type(self) -> str:
            return "lsp-agent-scripted"

        def bind_tools(self, tools: Any, *, tool_choice: str | None = None, **kwargs: Any) -> Any:
            return self

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            pos = min(self.idx, len(self.responses) - 1)
            self.idx += 1
            return ChatResult(generations=[ChatGeneration(message=self.responses[pos])])

        def _stream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> Iterator[ChatGenerationChunk]:
            msg = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            ai = msg.generations[0].message
            assert isinstance(ai, AIMessage)
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=ai.content, tool_calls=ai.tool_calls, id=ai.id)
            )

    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    server_script = tmp_path / "fake_lsp.py"
    server_script.write_text(FAKE_LSP_SERVER, encoding="utf-8")
    (ws_path / "demo.py").write_text("def greet():\n    return 1\n\ngreet()\n", encoding="utf-8")
    (ws_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws_path / "notes.unknownext").write_text("hello\n", encoding="utf-8")

    data_dir = tmp_path / "data"
    app_db = data_dir / "application.sqlite3"
    cp_db = init_checkpoint_db_path(data_dir)
    specs = {
        "python": LanguageServerSpec(
            language_id="python",
            file_extensions=(".py",),
            command=(sys.executable, str(server_script)),
        )
    }

    async with (
        ApplicationDatabase(app_db) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db)) as cp,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id, title="LSP agent", model="openai:gpt-4o-mini", mode="ask"
        )
        agent = build_coder_agent(
            model=_Scripted(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_diagnostics",
                                "args": {"relative_path": "demo.py"},
                                "id": "lsp-1",
                            },
                            {
                                "name": "find_definition",
                                "args": {"relative_path": "demo.py", "line": 3, "character": 0},
                                "id": "lsp-2",
                            },
                            {
                                "name": "find_references",
                                "args": {"relative_path": "demo.py", "line": 0, "character": 4},
                                "id": "lsp-3",
                            },
                            {
                                "name": "get_diagnostics",
                                "args": {"relative_path": "notes.unknownext"},
                                "id": "lsp-4",
                            },
                            {
                                "name": "get_diagnostics",
                                "args": {"relative_path": ".env"},
                                "id": "lsp-5",
                            },
                            {
                                "name": "find_definition",
                                "args": {
                                    "relative_path": "../escape.py",
                                    "line": 0,
                                    "character": 0,
                                },
                                "id": "lsp-6",
                            },
                        ],
                    ),
                    AIMessage(content="LSP inspection done."),
                ]
            ),
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            checkpointer=cp,
            permissions=PermissionsConfig(),
            receipts=receipts,
            language_servers=specs,
        )

        result = await run_agent_turn(
            agent=agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="openai:gpt-4o-mini",
            mode="ask",
            display_user_text="Inspect demo.py with LSP",
        )
        assert result.run.status == "succeeded"
        by_call = list(result.tool_events)
        assert any(name == "get_diagnostics" and "Unused var" in out for name, out in by_call)
        assert any(name == "find_definition" and '"line": 0' in out for name, out in by_call)
        assert any(name == "find_references" and '"line": 2' in out for name, out in by_call)
        assert any(name == "get_diagnostics" and "UNAVAILABLE:" in out for name, out in by_call)
        assert any(
            name == "get_diagnostics" and "DENIED:" in out and "sensitive" in out.lower()
            for name, out in by_call
        )
        assert any(
            name == "find_definition" and "DENIED:" in out and "traversal" in out.lower()
            for name, out in by_call
        )

        cur = await db.connection.execute(
            "SELECT COUNT(*) FROM tool_executions WHERE run_id = ?",
            (result.run.id,),
        )
        row = await cur.fetchone()
        assert row is not None and int(row[0]) == 6


def test_sec08_lsp_blocks_denied_and_ignored_paths_without_permissions(tmp_path: Path) -> None:
    """SEC-08: Enforce DEFAULT_DENY_GLOBS and ignored_dirs even when permissions=None."""
    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.workspace.tools.lsp import _validate_target_path

    ws = tmp_path / "repo"
    (ws / ".venv").mkdir(parents=True)
    (ws / ".git").mkdir(parents=True)
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws / ".venv" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".git" / "hook.py").write_text("x = 1\n", encoding="utf-8")

    # permissions=None must still block .env.
    _, _, err_env, denied_env = _validate_target_path(ws, ".env", None)
    assert err_env is not None and denied_env is True

    # ignored_dirs must be blocked even with default PermissionsConfig.
    for rel in (".venv/mod.py", ".git/hook.py"):
        _, _, err, denied = _validate_target_path(ws, rel, PermissionsConfig())
        assert err is not None and denied is True, f"Expected denial for {rel}"


@pytest.mark.asyncio
async def test_sec08_lsp_blocks_symlinked_workspace_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F13: Reject workspace-local executable path even when symlink targets outside workspace."""
    import shutil

    from coding_agent.workspace.lsp.client import (
        LanguageServerSpec,
        LspClient,
        LspUnavailableError,
    )

    ws = tmp_path / "ws"
    ws_bin = ws / ".venv" / "bin" / "fake-lsp"
    ws_bin.parent.mkdir(parents=True)
    ws_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    outside_exe = tmp_path / "outside-python"
    outside_exe.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda _exe: str(ws_bin))
    real_resolve = Path.resolve

    def _scoped_resolve(self: Path, strict: bool = False) -> Path:
        if self == ws_bin:
            return outside_exe
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _scoped_resolve)
    spec = LanguageServerSpec(
        language_id="python", command=(str(ws_bin),), file_extensions=(".py",)
    )
    client = LspClient(spec=spec, workspace_root=ws)
    with pytest.raises(LspUnavailableError, match="workspace-local"):
        await client.start()


@pytest.mark.asyncio
async def test_sec08_lsp_blocks_symlinked_workspace_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject launch when a symlinked parent directory aliases the workspace root."""
    import shutil

    from coding_agent.workspace.lsp.client import (
        LanguageServerSpec,
        LspClient,
        LspUnavailableError,
    )

    real_ws = tmp_path / "real" / "ws"
    real_ws.mkdir(parents=True)
    alias_parent = tmp_path / "alias" / "ws" / ".venv" / "bin"
    alias_exe = alias_parent / "python"
    outside_exe = tmp_path / "system-python"

    real_resolve = Path.resolve

    def _scoped_resolve(self: Path, strict: bool = False) -> Path:
        if self == alias_exe:
            return outside_exe
        if self == alias_parent:
            return real_ws / ".venv" / "bin"
        if self == tmp_path / "alias" / "ws":
            return real_ws
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(shutil, "which", lambda _exe: str(alias_exe))
    monkeypatch.setattr(Path, "resolve", _scoped_resolve)
    spec = LanguageServerSpec(
        language_id="python", command=(str(alias_exe),), file_extensions=(".py",)
    )
    client = LspClient(spec=spec, workspace_root=real_ws)
    with pytest.raises(LspUnavailableError, match="workspace-local"):
        await client.start()


def test_bug11_watcher_ignores_relative_dirs_only(tmp_path: Path) -> None:
    """BUG-11: Ignore only workspace-relative segments, not ancestor dirs named node_modules."""
    from coding_agent.workspace.lsp.watcher import WorkspaceWatcher

    async def _noop(_paths: list[Path]) -> None:
        return None

    ws = tmp_path / "node_modules" / "my_project"
    ws.mkdir(parents=True)
    watcher = WorkspaceWatcher(workspace_root=ws, on_changes=_noop)
    assert watcher._is_ignored(ws / "src" / "app.py") is False
    assert watcher._is_ignored(ws / "node_modules" / "pkg" / "index.js") is True


@pytest.mark.asyncio
async def test_seq3_lsp_client_manager_reuses_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seq 3 (BUG-10): Cache one warm LspClient per language and sync edits via watcher."""
    from coding_agent.workspace.lsp.client import (
        LanguageServerSpec,
        LspClient,
        LspClientManager,
    )

    started = 0
    closed = 0
    synced: list[Path] = []

    async def _fake_start(self: LspClient) -> dict[str, object]:
        nonlocal started
        started += 1
        self._proc = type("_P", (), {"returncode": None})()  # type: ignore[assignment]
        return {}

    async def _fake_close(self: LspClient) -> None:
        nonlocal closed
        closed += 1
        self._proc = None

    async def _fake_did_change(self: LspClient, path: Path, _text: str) -> int:
        synced.append(path)
        return 1

    monkeypatch.setattr(LspClient, "start", _fake_start)
    monkeypatch.setattr(LspClient, "close", _fake_close)
    monkeypatch.setattr(LspClient, "sync_document", _fake_did_change)

    app_py = tmp_path / "app.py"
    app_py.write_text("x = 1\n", encoding="utf-8")
    spec = LanguageServerSpec(language_id="python", command=("fake-lsp",), file_extensions=(".py",))
    mgr = LspClientManager()
    c1 = await mgr.get_client(spec=spec, workspace_root=tmp_path)
    c2 = await mgr.get_client(spec=spec, workspace_root=tmp_path)
    assert c1 is c2
    assert started == 1

    await mgr.sync_changes([app_py, tmp_path / "notes.txt"])
    assert synced == [app_py]

    await mgr.aclose()
    assert closed == 1


@pytest.mark.asyncio
async def test_phase2_collect_post_edit_diagnostics_and_hook(tmp_path: Path) -> None:
    """Phase 2: Post-edit LSP hook syncs changed Python files and appends diagnostics."""
    from types import SimpleNamespace

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage.database import ApplicationDatabase
    from coding_agent.storage.file_history import FileHistoryService
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.storage.sessions import SessionService
    from coding_agent.workspace.lsp.client import (
        LanguageServerSpec,
        LspClientManager,
        LspUnavailableError,
    )
    from coding_agent.workspace.tools.filesystem import build_filesystem_tools
    from coding_agent.workspace.tools.lsp import collect_post_edit_diagnostics

    ws = tmp_path / "ws"
    ws.mkdir()
    py_file = ws / "app.py"
    py_file.write_text("x: int = 'bad'\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws / "notes.txt").write_text("plain text\n", encoding="utf-8")

    spec = LanguageServerSpec(
        language_id="python",
        command=("fake-py-lsp",),
        file_extensions=(".py",),
    )

    class _FakeClient:
        def __init__(self, diags: list[dict[str, object]]) -> None:
            self.diagnostics: dict[str, list[dict[str, object]]] = {}
            self._next = diags
            self.synced: list[Path] = []

        async def sync_document(self, path: Path, _text: str) -> None:
            self.synced.append(path)
            self.diagnostics[str(path.resolve(strict=False))] = list(self._next)

        def get_diagnostics(self, path: Path) -> list[dict[str, object]]:
            return list(self.diagnostics.get(str(path.resolve(strict=False)), []))

    class _FakeManager(LspClientManager):
        def __init__(self, client: _FakeClient | None, *, unavailable: bool = False) -> None:
            super().__init__()
            self._client = client
            self._unavailable = unavailable

        async def get_client(  # type: ignore[override]
            self,
            *,
            spec: LanguageServerSpec,
            workspace_root: Path,
            deny_globs: tuple[str, ...] = (),
            ignored_dirs: tuple[str, ...] = (),
        ) -> _FakeClient:
            if self._unavailable or self._client is None:
                raise LspUnavailableError("server missing")
            return self._client

    diag_item = {"severity": 1, "message": "Type 'str' is not assignable to 'int'"}
    fake_client = _FakeClient([diag_item])
    mgr = _FakeManager(fake_client)
    summary = await collect_post_edit_diagnostics(
        workspace_root=ws,
        relative_paths=["app.py", "app.py", ".env", "notes.txt", "missing.py"],
        client_manager=mgr,
        language_servers={"python": spec},
        permissions=PermissionsConfig(),
        diagnostics_wait_seconds=0.2,
    )
    assert "app.py:" in summary
    assert "Type 'str' is not assignable to 'int'" in summary
    assert ".env" not in summary
    assert "notes.txt" not in summary
    assert "missing.py" not in summary
    assert len(fake_client.synced) == 1

    # Clean file reports no issues.
    clean_mgr = _FakeManager(_FakeClient([]))
    clean_summary = await collect_post_edit_diagnostics(
        workspace_root=ws,
        relative_paths=["app.py"],
        client_manager=clean_mgr,
        language_servers={"python": spec},
        permissions=PermissionsConfig(),
        diagnostics_wait_seconds=0.2,
    )
    assert clean_summary == "app.py: no issues reported."

    # Unavailable server reports non-fatal note instead of raising.
    unavail_summary = await collect_post_edit_diagnostics(
        workspace_root=ws,
        relative_paths=["app.py"],
        client_manager=_FakeManager(None, unavailable=True),
        language_servers={"python": spec},
        permissions=PermissionsConfig(),
        diagnostics_wait_seconds=0.2,
    )
    assert "LSP unavailable" in unavail_summary

    # No-op when client_manager is None.
    assert (
        await collect_post_edit_diagnostics(
            workspace_root=ws,
            relative_paths=["app.py"],
            client_manager=None,
        )
        == ""
    )

    # Verify build_filesystem_tools appends post_edit_hook output on changed write_file.
    db_path = tmp_path / "app.sqlite3"
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        ws_rec = await sessions.get_or_create_workspace(ws)
        session = await sessions.create_session(
            workspace_id=ws_rec.id,
            model="test:model",
            mode="build",
            title="p2",
        )
        run, _claim = await sessions.start_run(
            session_id=session.id,
            workspace_id=ws_rec.id,
            model="test:model",
            mode="build",
            config_hash="cfg",
        )
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        seen_paths: list[list[str]] = []

        async def _hook(root: Path, paths: object) -> str:
            assert root == ws
            assert isinstance(paths, list)
            seen_paths.append(list(paths))
            return "app.py: no issues reported."

        perms = PermissionsConfig(edit_policy="allow")
        tools = {
            t.name: t
            for t in build_filesystem_tools(
                permissions=perms,
                receipts=receipts,
                history=history,
                post_edit_hook=_hook,
            )
        }
        runtime = SimpleNamespace(
            context=SimpleNamespace(
                workspace_root=ws,
                mode="build",
                run_id=run.id,
            ),
            tool_call_id="tc-write-1",
        )
        out = await tools["write_file"].coroutine(
            relative_path="app.py",
            content="x: int = 1\n",
            runtime=runtime,
        )
        assert "--- Automatic LSP Diagnostics ---" in out
        assert "app.py: no issues reported." in out
        assert seen_paths == [["app.py"]]


@pytest.mark.asyncio
async def test_phase2_stale_versioned_diagnostics_rejected(tmp_path: Path) -> None:
    """Reject stale versioned publishDiagnostics and mark unversioned responses honestly."""
    import asyncio
    import json

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.workspace.lsp.client import (
        LanguageServerSpec,
        LspClient,
        LspClientManager,
        LspError,
        path_to_uri,
    )
    from coding_agent.workspace.tools.lsp import _await_diagnostics, collect_post_edit_diagnostics

    ws = tmp_path / "ws"
    ws.mkdir()
    py_file = ws / "sample.py"
    py_file.write_text("x: int = 'bad'\n", encoding="utf-8")
    resolved_key = str(py_file.resolve(strict=False))
    uri = path_to_uri(py_file.resolve(strict=False))

    spec = LanguageServerSpec(
        language_id="python",
        command=("fake-py-lsp",),
        file_extensions=(".py",),
    )

    # 1. Verify LspClient._read_loop drops outdated versioned publishDiagnostics.
    def _frame(payload: dict[str, object]) -> bytes:
        raw = json.dumps(payload).encode("utf-8")
        return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw

    reader = asyncio.StreamReader()
    client = LspClient(spec=spec, workspace_root=ws)
    client._doc_versions[uri] = 2
    reader.feed_data(
        _frame(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {
                    "uri": uri,
                    "version": 1,
                    "diagnostics": [{"severity": 1, "message": "stale v1 error"}],
                },
            }
        )
    )
    reader.feed_data(
        _frame(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {
                    "uri": uri,
                    "version": 2,
                    "diagnostics": [],
                },
            }
        )
    )
    reader.feed_eof()

    class _FakeProc:
        stdout = reader

    client._proc = _FakeProc()  # type: ignore[assignment]
    await client._read_loop()
    assert client.get_diagnostics(py_file) == []
    assert client.get_diagnostic_version(py_file) == 2

    # 2. _await_diagnostics rejects stale version and times out cleanly if no fresh version arrives.
    client.diagnostics[resolved_key] = [{"severity": 1, "message": "stale v2"}]
    client.diagnostic_versions[resolved_key] = 2
    with pytest.raises(LspError, match="No diagnostics published"):
        await _await_diagnostics(
            client,
            py_file,
            relative_path="sample.py",
            wait_seconds=0.1,
            expected_version=3,
        )

    # 3. Multiple consecutive edits: delayed v1 is ignored, fresh v2 is returned.
    class _SeqClient:
        def __init__(self) -> None:
            self.diagnostics: dict[str, list[dict[str, object]]] = {}
            self.diagnostic_versions: dict[str, int | None] = {}
            self._version = 0

        async def sync_document(self, path: Path, text: str) -> int:
            self._version += 1
            key = str(path.resolve(strict=False))
            # Simulate delayed stale notification from version 1 when on version 2.
            if self._version == 2:
                self.diagnostics[key] = [{"severity": 1, "message": "stale v1"}]
                self.diagnostic_versions[key] = 1

                async def _publish_fresh() -> None:
                    await asyncio.sleep(0.05)
                    self.diagnostics[key] = []
                    self.diagnostic_versions[key] = 2

                asyncio.create_task(_publish_fresh())
            else:
                self.diagnostics[key] = [{"severity": 1, "message": "v1 type error"}]
                self.diagnostic_versions[key] = self._version
            return self._version

        def get_diagnostics(self, path: Path) -> list[dict[str, object]]:
            return list(self.diagnostics.get(str(path.resolve(strict=False)), []))

        def get_document_version(self, _path: Path) -> int:
            return self._version

    class _Mgr(LspClientManager):
        def __init__(self, inner: object) -> None:
            super().__init__()
            self._inner = inner

        async def get_client(self, **_kwargs: object) -> object:  # type: ignore[override]
            return self._inner

    seq_mgr = _Mgr(_SeqClient())
    s1 = await collect_post_edit_diagnostics(
        workspace_root=ws,
        relative_paths=["sample.py"],
        client_manager=seq_mgr,
        language_servers={"python": spec},
        permissions=PermissionsConfig(),
        diagnostics_wait_seconds=0.5,
    )
    assert "v1 type error" in s1
    assert "freshness not guaranteed" not in s1

    py_file.write_text("x: int = 1\n", encoding="utf-8")
    s2 = await collect_post_edit_diagnostics(
        workspace_root=ws,
        relative_paths=["sample.py"],
        client_manager=seq_mgr,
        language_servers={"python": spec},
        permissions=PermissionsConfig(),
        diagnostics_wait_seconds=0.5,
    )
    assert "no issues reported." in s2
    assert "stale v1" not in s2

    # 4. Unversioned publishDiagnostics accepted with explicit honesty note.
    class _UnversionedClient:
        def __init__(self) -> None:
            self.diagnostics: dict[str, list[dict[str, object]]] = {}
            self.diagnostic_versions: dict[str, int | None] = {}

        async def sync_document(self, path: Path, _text: str) -> int:
            key = str(path.resolve(strict=False))
            self.diagnostics[key] = []
            self.diagnostic_versions[key] = None
            return 1

        def get_diagnostics(self, path: Path) -> list[dict[str, object]]:
            return list(self.diagnostics.get(str(path.resolve(strict=False)), []))

    s_unver = await collect_post_edit_diagnostics(
        workspace_root=ws,
        relative_paths=["sample.py"],
        client_manager=_Mgr(_UnversionedClient()),
        language_servers={"python": spec},
        permissions=PermissionsConfig(),
        diagnostics_wait_seconds=0.2,
    )
    assert "no issues reported." in s_unver
    assert "unversioned LSP response; freshness not guaranteed" in s_unver
