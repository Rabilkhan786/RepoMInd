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
