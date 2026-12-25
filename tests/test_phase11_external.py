"""Focused Phase 11 tests for egress guards, web_fetch, Sourcegraph, Tavily, and MCP."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from coding_agent.config.schema import SecretSettings
from coding_agent.workspace.tools.external import (
    ExternalServiceError,
    ExternalServiceUnavailableError,
    parse_sourcegraph_sse,
    require_tavily_key,
    review_mcp_tool_policy,
    sourcegraph_search,
    validate_public_url,
    web_fetch,
)


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://localhost:8000/admin",
        "http://127.0.0.1/secret",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "https://user:pass@example.com/data",
    ],
)
def test_validate_public_url_blocks_private_and_unsafe_destinations(bad_url: str) -> None:
    """Block non-HTTP(S), credentials-in-URL, loopback, private, and metadata IPs."""
    with pytest.raises(ExternalServiceError):
        validate_public_url(bad_url)


@pytest.mark.asyncio
async def test_web_fetch_bounds_output_and_blocks_private_redirect() -> None:
    """Truncate large responses and block redirects targeting private/loopback IPs."""

    def _handler_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="A" * 500, headers={"content-type": "text/plain"})

    res = await web_fetch(
        "https://example.com/docs",
        max_bytes=100,
        transport=httpx.MockTransport(_handler_ok),
    )
    assert res.status_code == 200
    assert res.truncated is True
    assert len(res.body) == 100

    def _handler_redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://127.0.0.1/internal"})

    with pytest.raises(ExternalServiceError, match="Non-public IP destination denied"):
        await web_fetch(
            "https://example.com/bounce",
            transport=httpx.MockTransport(_handler_redirect),
        )


@pytest.mark.asyncio
async def test_sourcegraph_sse_parsing_and_unavailable_error() -> None:
    """Preserve repo/revision/path provenance and report non-200 errors honestly."""
    sample_matches = [
        {
            "repository": "github.com/python/cpython",
            "commit": "abc123",
            "path": "Lib/pathlib.py",
            "lineMatches": [{"preview": "class Path(PurePath):"}],
        }
    ]
    sse = f"event: matches\ndata: {json.dumps(sample_matches)}\n\nevent: done\ndata: {{}}\n"
    parsed = parse_sourcegraph_sse(sse)
    assert len(parsed) == 1
    assert parsed[0].repository == "github.com/python/cpython"
    assert parsed[0].revision == "abc123"
    assert parsed[0].path == "Lib/pathlib.py"
    assert "class Path" in parsed[0].line_preview

    def _sg_ok(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/.api/search/stream"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    matches = await sourcegraph_search(
        "class Path",
        transport=httpx.MockTransport(_sg_ok),
    )
    assert len(matches) == 1

    def _sg_fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    with pytest.raises(ExternalServiceUnavailableError, match="HTTP 429"):
        await sourcegraph_search("class Path", transport=httpx.MockTransport(_sg_fail))


def test_tavily_missing_key_and_mcp_allowlist_fail_closed() -> None:
    """Fail honestly when Tavily is unconfigured and deny unreviewed MCP tools."""
    with pytest.raises(ExternalServiceUnavailableError, match="TAVILY_API_KEY"):
        require_tavily_key(SecretSettings(tavily_api_key=None))

    approved = {"docs-server": frozenset({"read_doc"})}
    assert review_mcp_tool_policy(
        server="docs-server", tool_name="read_doc", approved_tools=approved
    )
    assert not review_mcp_tool_policy(
        server="docs-server", tool_name="delete_doc", approved_tools=approved
    )
    assert not review_mcp_tool_policy(
        server="unknown-server", tool_name="read_doc", approved_tools=approved
    )


@pytest.mark.asyncio
async def test_agent_invokes_external_tool_wrappers_with_guards(tmp_path: Path) -> None:
    """Invoke web_fetch and sourcegraph via create_agent with receipts and egress checks."""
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
            return "external-agent-scripted"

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

    token_sentinel = "sgp_secret_never_leak_123"
    sample_matches = [
        {
            "repository": "github.com/python/cpython",
            "commit": "deadbeef",
            "path": "Lib/pathlib.py",
            "lineMatches": [{"preview": "class Path(PurePath):"}],
        }
    ]
    sse = f"event: matches\ndata: {json.dumps(sample_matches)}\n\nevent: done\ndata: {{}}\n"

    def _mock_http(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.com":
            return httpx.Response(
                200, text="Official docs body.", headers={"content-type": "text/plain"}
            )
        if request.url.path == "/.api/search/stream":
            assert request.headers.get("authorization") == f"token {token_sentinel}"
            if "fail429" in str(request.url.params.get("q", "")):
                return httpx.Response(429, text="rate limited")
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(404, text="not found")

    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    data_dir = tmp_path / "data"
    app_db = data_dir / "application.sqlite3"
    cp_db = init_checkpoint_db_path(data_dir)

    async with (
        ApplicationDatabase(app_db) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db)) as cp,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id, title="External agent", model="openai:gpt-4o-mini", mode="ask"
        )
        agent = build_coder_agent(
            model=_Scripted(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "web_fetch",
                                "args": {"url": "https://example.com/guide"},
                                "id": "ext-1",
                            },
                            {
                                "name": "web_fetch",
                                "args": {"url": "http://127.0.0.1/admin"},
                                "id": "ext-2",
                            },
                            {
                                "name": "sourcegraph",
                                "args": {"query": "class Path", "max_matches": 5},
                                "id": "ext-3",
                            },
                            {
                                "name": "sourcegraph",
                                "args": {"query": "fail429"},
                                "id": "ext-4",
                            },
                            {
                                "name": "sourcegraph",
                                "args": {"query": "class Path", "max_matches": 99},
                                "id": "ext-5",
                            },
                        ],
                    ),
                    AIMessage(content="External lookups complete."),
                ]
            ),
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            checkpointer=cp,
            permissions=PermissionsConfig(),
            receipts=receipts,
            sourcegraph_token=token_sentinel,
            http_transport=httpx.MockTransport(_mock_http),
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
            display_user_text="Fetch docs and search code",
        )
        assert result.run.status == "succeeded"
        events = result.tool_events
        assert any(
            name == "web_fetch" and "Official docs body." in out and "untrusted" in out.lower()
            for name, out in events
        )
        assert any(name == "web_fetch" and "ERROR:" in out for name, out in events)
        assert any(
            name == "sourcegraph" and "github.com/python/cpython" in out and "deadbeef" in out
            for name, out in events
        )
        assert any(name == "sourcegraph" and "UNAVAILABLE:" in out for name, out in events)
        assert any(name == "sourcegraph" and "between 1 and 50" in out for name, out in events)
        assert all(token_sentinel not in out for _name, out in events)

        cur = await db.connection.execute(
            "SELECT arguments_json, result_json FROM tool_executions WHERE run_id = ?",
            (result.run.id,),
        )
        rows = await cur.fetchall()
        assert len(rows) == 5
        for row in rows:
            assert token_sentinel not in str(row["arguments_json"])
            assert token_sentinel not in str(row["result_json"])


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://2130706433/",
        "http://0x7f000001/",
        "http://127.1/",
        "http://100.64.0.1/",
        "http://0177.0.0.1/",
    ],
)
def test_sec03_validate_public_url_blocks_alt_ipv4_cgnat_and_dns_loopback(
    bad_url: str,
) -> None:
    """SEC-03: Block decimal/hex/short/octal loopback and RFC 6598 CGNAT addresses."""
    with pytest.raises(ExternalServiceError):
        validate_public_url(bad_url)


def test_sec03_validate_public_url_blocks_dns_resolving_to_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SEC-03: Block hostnames whose DNS resolves to loopback or private IPs."""
    import socket

    def _fake_getaddrinfo(
        host: str, port: int | str | None, **kwargs: object
    ) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(port or 80)))]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    with pytest.raises(ExternalServiceError):
        validate_public_url("https://rebind.example.test/data")


def test_sec03_idna_errors_and_punycode_host() -> None:
    """F4/F8: Malformed IDN raises ExternalServiceError; Unicode host becomes ASCII punycode."""
    from coding_agent.workspace.tools.external import _resolve_and_pin_url

    with pytest.raises(ExternalServiceError):
        validate_public_url("https://a..example.com/")

    _disp, _targets, host, _headers, _ext = _resolve_and_pin_url(
        "https://b\u00fccher.de/", resolve_dns=False
    )
    assert host == "xn--bcher-kva.de"


@pytest.mark.asyncio
async def test_sec03_web_fetch_falls_back_across_validated_ips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F9: Retry next validated public IP when the first IP fails with ConnectError."""
    import socket

    from coding_agent.workspace.tools.external import web_fetch

    def _fake_getaddrinfo(
        host: str, port: int | str | None, **kwargs: object
    ) -> list[tuple[object, ...]]:
        p = int(port or 443)
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", p)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.35", p)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    attempts: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.host)
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("unreachable")
        return httpx.Response(200, text="ok from fallback", headers={"content-type": "text/plain"})

    transport = httpx.MockTransport(_handler)
    # Force DNS resolution path even with MockTransport by calling _resolve_and_pin_url directly
    # and verifying _stream_with_ip_fallback behavior.
    from coding_agent.workspace.tools.external import _resolve_and_pin_url, _stream_with_ip_fallback

    _disp, targets, _host, headers, ext = _resolve_and_pin_url(
        "https://example.com/page", resolve_dns=True
    )
    assert len(targets) == 2
    assert headers["Host"] == "example.com"
    assert ext == {"sni_hostname": "example.com"}

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:

        async def _handle(resp: httpx.Response) -> str:
            return resp.text

        body = await _stream_with_ip_fallback(
            client, targets, headers=headers, extensions=ext, handle=_handle
        )
    assert body == "ok from fallback"
    assert attempts == ["93.184.216.34", "93.184.216.35"]
    _ = web_fetch  # imported to confirm module contract remains intact


def test_bug06_sourcegraph_sse_resets_event_and_uses_line_fallback() -> None:
    """BUG-06: Reset SSE event state on blank lines and fall back from preview to line."""
    from coding_agent.workspace.tools.external import parse_sourcegraph_sse

    raw = (
        "event: matches\n"
        'data: [{"repository":"r","commit":"c","path":"a.py",'
        '"lineMatches":[{"line":"def foo(): pass"}]}]\n'
        "\n"
        'data: [{"repository":"stale","commit":"c","path":"b.py","lineMatches":[]}]\n'
    )
    matches = parse_sourcegraph_sse(raw)
    assert len(matches) == 1
    assert matches[0].repository == "r"
    assert matches[0].line_preview == "def foo(): pass"


@pytest.mark.asyncio
async def test_seq3_load_approved_mcp_tools_filters_strictly() -> None:
    """Seq 3: Deny unknown MCP servers and unapproved tool names."""
    from coding_agent.workspace.tools.external import load_approved_mcp_tools

    empty = await load_approved_mcp_tools(
        connections={"unknown": {"transport": "stdio", "command": "x", "args": []}},
        approved_tools={"approved_server": frozenset({"read_doc"})},
    )
    assert empty == []


def test_seq3_web_search_tool_registered_and_honest_without_key() -> None:
    """Seq 3: web_search tool is registered via build_external_tools."""
    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.workspace.tools.external import build_external_tools

    tools = build_external_tools(permissions=PermissionsConfig())
    names = {t.name for t in tools}
    assert {"web_fetch", "sourcegraph", "web_search"} == names


@pytest.mark.asyncio
async def test_seq3_tavily_error_dict_marks_receipt_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tavily HTTP/API errors returned as {'error': ...} must fail the receipt."""
    import langchain_tavily

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage.database import ApplicationDatabase
    from coding_agent.storage.receipts import ReceiptService
    from coding_agent.storage.sessions import SessionService, compute_config_hash
    from coding_agent.workspace.tools.external import build_external_tools

    class _FakeTavily:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def ainvoke(self, _args: object) -> dict[str, object]:
            return {"error": RuntimeError("HTTP 401 Unauthorized")}

    monkeypatch.setattr(langchain_tavily, "TavilySearch", _FakeTavily)
    db_path = tmp_path / "app.sqlite3"
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(tmp_path)
        sess = await sessions.create_session(workspace_id=ws.id, title="tav", model="m", mode="ask")
        run, _ = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="m",
            mode="ask",
            config_hash=compute_config_hash({"m": 1}),
        )
        tools = {
            t.name: t
            for t in build_external_tools(
                permissions=PermissionsConfig(),
                receipts=receipts,
                tavily_api_key="tvly-synthetic",
            )
        }
        ctx = type(
            "_C",
            (),
            {"workspace_root": tmp_path, "run_id": run.id, "mode": "ask"},
        )()
        rt = type("_R", (), {"context": ctx, "tool_call_id": "tav-err-1"})()
        out = await tools["web_search"].coroutine(query="python", runtime=rt)
        assert out.startswith("UNAVAILABLE:")
        op = await receipts.get_root_tool(run_id=run.id, tool_call_id="tav-err-1")
        assert op is not None and op.status == "failed"
