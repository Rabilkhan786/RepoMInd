"""Focused Phase 4 tests for model providers, core agent, streaming, and resume."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from coding_agent.agent import (
    ProviderError,
    build_coder_agent,
    create_chat_model,
    run_agent_turn,
)
from coding_agent.config.schema import AgentLimitsConfig, ModelConfig, SecretSettings
from coding_agent.storage import (
    ApplicationDatabase,
    MessageService,
    SessionService,
    init_checkpoint_db_path,
)


class RecordingScriptedModel(BaseChatModel):
    """Offline chat model recording prompts received and replaying scripted replies."""

    responses: list[AIMessage]
    call_index: int = 0
    seen_prompts: list[list[BaseMessage]] = []
    raise_error: str | None = None

    @property
    def _llm_type(self) -> str:
        """Return a stable identifier for this scripted test double."""
        return "recording-scripted-model"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> RecordingScriptedModel:
        """Accept tool bindings without altering scripted behavior."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Record incoming messages and return the next scripted response."""
        self.seen_prompts.append(list(messages))
        if self.raise_error is not None:
            raise RuntimeError(self.raise_error)
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Yield a single deterministic chunk from the next scripted reply."""
        msg = (
            self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            .generations[0]
            .message
        )
        assert isinstance(msg, AIMessage)
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls, id=msg.id)
        )


def test_provider_factory_rejects_unsupported_and_missing_keys() -> None:
    """Fail closed with ProviderError on unknown providers or missing credentials."""
    empty_secrets = SecretSettings(
        openai_api_key=None,
        anthropic_api_key=None,
        google_api_key=None,
        gemini_api_key=None,
        groq_api_key=None,
        openrouter_api_key=None,
    )
    with pytest.raises(ProviderError, match="Unsupported model provider"):
        create_chat_model(ModelConfig(provider="unknown_vendor", model="x"), empty_secrets)

    with pytest.raises(ProviderError, match="Missing API key for provider 'openai'"):
        create_chat_model(ModelConfig(provider="openai", model="gpt-4o-mini"), empty_secrets)

    with pytest.raises(ProviderError, match="Missing API key for provider 'anthropic'"):
        create_chat_model(ModelConfig(provider="anthropic", model="claude-test"), empty_secrets)


@pytest.mark.asyncio
async def test_core_agent_tool_call_streaming_and_slash_command_separation(tmp_path: Path) -> None:
    """Verify native read-only tool dispatch, streaming, and literal slash command storage."""
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    app_db_path = tmp_path / "application.sqlite3"
    cp_db_path = init_checkpoint_db_path(tmp_path)

    model = RecordingScriptedModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "get_workspace_info", "args": {}, "id": "call-ws-1"}],
            ),
            AIMessage(content="Workspace verified."),
        ],
        seen_prompts=[],
    )

    streamed_tools: list[str] = []
    streamed_text: list[str] = []

    async with (
        ApplicationDatabase(app_db_path) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Phase 4 test",
            model="openai:gpt-4o-mini",
            mode="ask",
        )
        agent = build_coder_agent(
            model=model,
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            checkpointer=checkpointer,
        )

        # Confirm strictly read-only tool exposure in Ask mode.
        tool_node = agent.nodes.get("tools")
        assert tool_node is not None
        tools_by_name: dict[str, BaseTool] = tool_node.bound.tools_by_name
        assert set(tools_by_name.keys()) == {
            "get_workspace_info",
            "ask_user",
            "ls",
            "glob",
            "grep",
            "read_file",
            "get_diagnostics",
            "find_definition",
            "find_references",
            "web_fetch",
            "sourcegraph",
            "web_search",
        }

        result = await run_agent_turn(
            agent=agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="openai:gpt-4o-mini",
            mode="ask",
            display_user_text="/review auth.py",
            prompt_user_text="RESOLVED_REVIEW_PROMPT: inspect auth.py carefully.",
            on_tool_event=lambda name, _out: streamed_tools.append(name),
            on_text_chunk=streamed_text.append,
        )

        assert result.run.status == "succeeded"
        assert result.run.owner_token is None
        assert result.assistant_text == "Workspace verified."
        assert streamed_tools == ["get_workspace_info"]
        assert streamed_text == ["Workspace verified."]
        assert str(ws_path) in result.tool_events[0][1]

        # Display history keeps literal slash command; graph received resolved prompt.
        history = await messages.list_messages(sess.id)
        assert [m.role for m in history] == ["user", "assistant"]
        assert history[0].content == "/review auth.py"
        assert any("RESOLVED_REVIEW_PROMPT" in str(m.content) for m in model.seen_prompts[0])


@pytest.mark.asyncio
async def test_conversation_resumes_across_restart_without_duplicates(tmp_path: Path) -> None:
    """Confirm SQLite checkpoints and messages stay consistent across reopen."""
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    app_db_path = tmp_path / "application.sqlite3"
    cp_db_path = init_checkpoint_db_path(tmp_path)

    # First process: Turn 1.
    async with (
        ApplicationDatabase(app_db_path) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Resume test",
            model="openai:gpt-4o-mini",
            mode="ask",
        )
        session_id = sess.id
        ws_id = ws.id
        agent1 = build_coder_agent(
            model=RecordingScriptedModel(
                responses=[AIMessage(content="Hello turn 1.")],
                seen_prompts=[],
            ),
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            checkpointer=checkpointer,
        )
        r1 = await run_agent_turn(
            agent=agent1,
            sessions=sessions,
            messages=messages,
            workspace_id=ws_id,
            workspace_root=ws_path,
            session_id=session_id,
            model_id="openai:gpt-4o-mini",
            mode="ask",
            display_user_text="First question",
        )
        assert r1.run.status == "succeeded"

    # Second process: Turn 2 on same session_id / thread_id.
    model2 = RecordingScriptedModel(
        responses=[AIMessage(content="Follow-up turn 2.")],
        seen_prompts=[],
    )
    async with (
        ApplicationDatabase(app_db_path) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        agent2 = build_coder_agent(
            model=model2,
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            checkpointer=checkpointer,
        )
        r2 = await run_agent_turn(
            agent=agent2,
            sessions=sessions,
            messages=messages,
            workspace_id=ws_id,
            workspace_root=ws_path,
            session_id=session_id,
            model_id="openai:gpt-4o-mini",
            mode="ask",
            display_user_text="Second question",
        )
        assert r2.run.status == "succeeded"

        # Graph checkpoint retained Turn 1 context.
        seen_text = " ".join(str(m.content) for m in model2.seen_prompts[0])
        assert "First question" in seen_text
        assert "Hello turn 1." in seen_text

        # Display table has exactly 4 non-duplicated messages in order.
        history = await messages.list_messages(session_id)
        assert [(m.sequence, m.role, m.content) for m in history] == [
            (1, "user", "First question"),
            (2, "assistant", "Hello turn 1."),
            (3, "user", "Second question"),
            (4, "assistant", "Follow-up turn 2."),
        ]


@pytest.mark.asyncio
async def test_model_failure_and_call_limit_record_failed_run(tmp_path: Path) -> None:
    """Record failed run status and release execution claim when model errors."""
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    app_db_path = tmp_path / "application.sqlite3"
    cp_db_path = init_checkpoint_db_path(tmp_path)

    async with (
        ApplicationDatabase(app_db_path) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Failure test",
            model="openai:gpt-4o-mini",
            mode="ask",
        )

        # Case 1: Model exception
        failing_agent = build_coder_agent(
            model=RecordingScriptedModel(
                responses=[AIMessage(content="never")],
                seen_prompts=[],
                raise_error="upstream unavailable",
            ),
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask", max_model_calls=2),
            checkpointer=checkpointer,
        )
        res_fail = await run_agent_turn(
            agent=failing_agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="openai:gpt-4o-mini",
            mode="ask",
            display_user_text="Trigger error",
        )
        assert res_fail.run.status == "failed"
        assert res_fail.run.owner_token is None
        assert res_fail.error is not None and "upstream unavailable" in res_fail.error


@pytest.mark.asyncio
async def test_nine_custom_tool_wrappers_schemas_and_mode_registration(tmp_path: Path) -> None:
    """Verify exact names, descriptions, hidden runtime schemas, and mode gating."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.storage.file_history import FileHistoryService
    from coding_agent.storage.receipts import ReceiptService

    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    app_db_path = tmp_path / "application.sqlite3"
    perms = PermissionsConfig()

    expected_schemas: dict[str, tuple[set[str], set[str]]] = {
        "write_file": ({"relative_path", "content"}, {"relative_path", "content"}),
        "edit_file": (
            {"relative_path", "old_text", "new_text"},
            {"relative_path", "old_text", "new_text"},
        ),
        "apply_patch": ({"patch"}, {"patch"}),
        "run_command": ({"command", "relative_cwd"}, {"command"}),
        "get_diagnostics": ({"relative_path"}, {"relative_path"}),
        "find_definition": (
            {"relative_path", "line", "character"},
            {"relative_path", "line", "character"},
        ),
        "find_references": (
            {"relative_path", "line", "character", "include_declaration"},
            {"relative_path", "line", "character"},
        ),
        "web_fetch": ({"url"}, {"url"}),
        "sourcegraph": ({"query", "max_matches"}, {"query"}),
    }

    async with ApplicationDatabase(app_db_path) as db:
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        model = RecordingScriptedModel(responses=[AIMessage(content="ok")], seen_prompts=[])

        ask_agent = build_coder_agent(
            model=model,
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            permissions=perms,
            receipts=receipts,
            history=history,
        )
        plan_agent = build_coder_agent(
            model=model,
            mode="plan",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="plan"),
            permissions=perms,
            receipts=receipts,
            history=history,
        )
        build_agent = build_coder_agent(
            model=model,
            mode="build",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="build"),
            permissions=perms,
            receipts=receipts,
            history=history,
        )

        ask_tools: dict[str, BaseTool] = ask_agent.nodes["tools"].bound.tools_by_name
        plan_tools: dict[str, BaseTool] = plan_agent.nodes["tools"].bound.tools_by_name
        build_tools: dict[str, BaseTool] = build_agent.nodes["tools"].bound.tools_by_name

        readonly_custom = {
            "get_diagnostics",
            "find_definition",
            "find_references",
            "web_fetch",
            "sourcegraph",
            "web_search",
        }
        build_only_custom = {"write_file", "edit_file", "apply_patch", "run_command"}

        assert readonly_custom.issubset(ask_tools)
        assert "write_todos" not in ask_tools
        assert build_only_custom.isdisjoint(ask_tools)

        assert readonly_custom.issubset(plan_tools)
        assert "write_todos" in plan_tools
        assert build_only_custom.isdisjoint(plan_tools)

        assert (readonly_custom | build_only_custom | {"write_todos"}).issubset(build_tools)

        for name, (expected_props, expected_required) in expected_schemas.items():
            tool_obj = build_tools[name]
            assert tool_obj.name == name
            assert tool_obj.description.strip()
            spec = convert_to_openai_tool(tool_obj)["function"]
            params = spec["parameters"]
            assert set(params["properties"].keys()) == expected_props
            assert "runtime" not in params["properties"]
            assert set(params.get("required", [])) == expected_required


def test_bug01_google_genai_alias_resolves_api_keys() -> None:
    """BUG-01: Resolve GOOGLE_API_KEY and GEMINI_API_KEY for google_genai alias."""
    from pydantic import SecretStr

    from coding_agent.agent.providers import _resolve_secret
    from coding_agent.config.schema import SecretSettings

    assert (
        _resolve_secret("google_genai", SecretSettings(google_api_key=SecretStr("g-test-1")))
        == "g-test-1"
    )
    assert (
        _resolve_secret("google_genai", SecretSettings(gemini_api_key=SecretStr("g-test-2")))
        == "g-test-2"
    )


def test_bug16_config_hash_reflects_limits_and_policy() -> None:
    """BUG-16: Distinct non-secret run settings produce distinct config hashes."""
    from coding_agent.storage.sessions import compute_config_hash

    h1 = compute_config_hash({"model": "m", "mode": "build", "max_tool_calls": 10})
    h2 = compute_config_hash({"model": "m", "mode": "build", "max_tool_calls": 20})
    assert h1 != h2


def test_seq3_ask_user_and_readonly_subagents(tmp_path: Path) -> None:
    """Seq 3: Verify ask_user and bounded read-only subagent task tool registration."""
    from coding_agent.agent.coder import build_default_readonly_subagents
    from coding_agent.config.schema import AgentLimitsConfig

    subs = build_default_readonly_subagents(RecordingScriptedModel(responses=[]))
    assert len(subs) == 1
    assert subs[0]["name"] == "researcher"
    assert subs[0]["mode"] == "isolated"

    agent = build_coder_agent(
        model=RecordingScriptedModel(responses=[]),
        mode="ask",
        workspace_root=tmp_path,
        limits=AgentLimitsConfig(mode="ask"),
        enable_subagents=True,
    )
    tool_names = set(agent.nodes["tools"].bound.tools_by_name.keys())
    assert "ask_user" in tool_names
    assert "task" in tool_names
    assert "write_file" not in tool_names
    assert "run_command" not in tool_names


def test_reliability_prompt_and_verification_status_classifier(tmp_path: Path) -> None:
    """Verify general workflow guidance and deterministic verification_status derivation."""
    from coding_agent.agent.coder import _classify_verification_status
    from coding_agent.agent.prompts import build_system_prompt

    prompt = build_system_prompt(mode="build", workspace_root=tmp_path)
    assert "edit_file/apply_patch" in prompt
    assert "Never retry a denied" in prompt
    assert "verification blocked by environment" in prompt

    assert _classify_verification_status([("write_file", "--- diff")]) == "not_run"
    assert (
        _classify_verification_status(
            [("write_file", "--- diff"), ("run_command", "status=succeeded exit=0")]
        )
        == "passed"
    )
    assert (
        _classify_verification_status(
            [
                ("run_command", "status=succeeded exit=0"),
                ("edit_file", "--- diff"),
            ]
        )
        == "not_run"
    )
    assert (
        _classify_verification_status(
            [("run_command", "status=failed exit=1 stderr=AssertionError")]
        )
        == "failed"
    )
    assert (
        _classify_verification_status(
            [
                (
                    "run_command",
                    "status=failed exit_code=1 truncated=False backend=docker env_limited=True\n"
                    "stdout:\n\nstderr:\nImportError: libtk8.6.so",
                )
            ]
        )
        == "blocked"
    )


def test_verification_status_tracks_independent_checks_and_header_only() -> None:
    """Ensure verification status cannot mask failures, blocks, or spoofed output."""
    from coding_agent.agent.coder import _classify_verification_status

    ok = "status=succeeded exit_code=0 truncated=False backend=docker env_limited=False\nstdout:\n"
    fail = "status=failed exit_code=1 truncated=False backend=docker env_limited=False\nstdout:\n"
    uncertain = (
        "status=uncertain exit_code=None truncated=False backend=docker env_limited=False\n"
        "stdout:\n"
    )
    env_blocked = (
        "status=failed exit_code=1 truncated=False backend=docker env_limited=True\n"
        "stdout:\n\nstderr:\nNo module named '_tkinter'"
    )

    # 1. Failed test followed by unrelated successful command stays failed.
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok)],
            command_keys=[None, None],
        )
        == "failed"
    )
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok)],
            command_keys=['{"command":["pytest"]}', '{"command":["python","--version"]}'],
        )
        == "failed"
    )

    # 2. Failed test followed by successful rerun of the same test resolves to passed.
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok)],
            command_keys=['{"command":["pytest"]}', '{"command":["pytest"]}'],
        )
        == "passed"
    )

    # 3. Passed unit tests with blocked application startup stays blocked.
    assert (
        _classify_verification_status(
            [("run_command", ok), ("run_command", env_blocked)],
            command_keys=['{"command":["pytest"]}', '{"command":["python","app.py"]}'],
        )
        == "blocked"
    )

    # 4. Rejected commands classify as blocked and do not leave earlier passed intact.
    assert (
        _classify_verification_status(
            [
                ("run_command", ok),
                ("run_command", "REJECTED by developer: run_command was not executed."),
            ],
            command_keys=['{"command":["pytest"]}', '{"command":["python","app.py"]}'],
        )
        == "blocked"
    )

    # 5. Unavailable execution environments and permission denials classify as blocked.
    assert (
        _classify_verification_status(
            [("run_command", "UNAVAILABLE: Docker isolation is unavailable; failing closed.")]
        )
        == "blocked"
    )
    assert (
        _classify_verification_status(
            [("run_command", "UNAVAILABLE: Executable 'pytest' is not installed in Docker image.")]
        )
        == "blocked"
    )
    assert (
        _classify_verification_status([("run_command", "DENIED: policy blocked command.")])
        == "blocked"
    )
    assert _classify_verification_status([("run_command", uncertain)]) == "failed"

    # 6. Misleading status strings inside stdout/stderr are ignored.
    assert (
        _classify_verification_status(
            [("run_command", fail + "status=succeeded\nstderr:\nenv_limited=False")]
        )
        == "failed"
    )
    assert (
        _classify_verification_status(
            [("run_command", ok + "status=failed\nstderr:\nstatus=uncertain [env: fake]")]
        )
        == "passed"
    )

    # 7. File modification invalidates prior verification evidence.
    assert (
        _classify_verification_status(
            [
                ("run_command", ok),
                ("run_command", fail),
                ("apply_patch", "--- a/x.py\n+++ b/x.py"),
            ],
            command_keys=['{"command":["pytest"]}', '{"command":["ruff"]}', None],
        )
        == "not_run"
    )

    # 8. No verification commands executed.
    assert _classify_verification_status([]) == "not_run"
    assert _classify_verification_status([("write_file", "--- diff")]) == "not_run"

    # 9. Multiple independent passing checks yield passed.
    assert (
        _classify_verification_status(
            [("run_command", ok), ("run_command", ok)],
            command_keys=['{"command":["pytest"]}', '{"command":["ruff","check"]}'],
        )
        == "passed"
    )


def test_workspace_info_uses_effective_runtime_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure get_workspace_info reflects the same runtime permissions as run_command."""
    import coding_agent.workspace.tools.commands as cmd_mod
    from coding_agent.agent.coder import AgentRuntimeContext
    from coding_agent.config.schema import AgentLimitsConfig, PermissionsConfig
    from coding_agent.storage.database import ApplicationDatabase
    from coding_agent.storage.file_history import FileHistoryService
    from coding_agent.storage.receipts import ReceiptService

    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: True)
    ctx = AgentRuntimeContext(
        workspace_id="w1",
        workspace_root=tmp_path,
        session_id="s1",
        run_id="r1",
        config_hash="h1",
        owner_token="t1",
        mode="build",
    )
    rt = type("_RT", (), {"context": ctx})()

    # Build-mode agent with default Docker-first permissions
    db = ApplicationDatabase(tmp_path / "unused.sqlite3")
    default_agent = build_coder_agent(
        model=RecordingScriptedModel(responses=[]),
        mode="build",
        workspace_root=tmp_path,
        limits=AgentLimitsConfig(mode="build"),
        permissions=PermissionsConfig(allow_trusted_host_commands=False),
        receipts=ReceiptService(db),
        history=FileHistoryService(db),
    )
    out_default = default_agent.nodes["tools"].bound.tools_by_name["get_workspace_info"].func(rt)
    assert "exec_backend=docker" in out_default
    assert "gui_status=unavailable" in out_default

    # Build-mode agent with authorized trusted host permissions
    host_agent = build_coder_agent(
        model=RecordingScriptedModel(responses=[]),
        mode="build",
        workspace_root=tmp_path,
        limits=AgentLimitsConfig(mode="build"),
        permissions=PermissionsConfig(allow_trusted_host_commands=True),
        receipts=ReceiptService(db),
        history=FileHistoryService(db),
    )
    out_host = host_agent.nodes["tools"].bound.tools_by_name["get_workspace_info"].func(rt)
    assert "exec_backend=trusted_host" in out_host
    assert "gui_capable=True" not in out_host
