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
        "run_command": ({"action", "command", "process_id", "relative_cwd"}, set()),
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

    # 10. Default relative_cwd normalizes to the same key; distinct cwds stay independent.
    from coding_agent.agent.coder import _normalize_command_key, _record_run_command_keys

    k_default = _normalize_command_key({"command": ["python", "app.py"]})
    k_explicit = _normalize_command_key({"command": ["python", "app.py"], "relative_cwd": "."})
    k_subdir = _normalize_command_key({"command": ["python", "app.py"], "relative_cwd": "sub"})
    assert k_default == k_explicit
    assert k_default != k_subdir
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok)],
            command_keys=[k_default, k_explicit],
        )
        == "passed"
    )
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok)],
            command_keys=[k_default, k_subdir],
        )
        == "failed"
    )

    seeded: dict[str, str] = {}
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {"id": "call-1", "name": "run_command", "args": {"command": ["pytest"]}},
        ],
    )
    _record_run_command_keys(ai_msg, seeded)
    assert seeded["call-1"] == _normalize_command_key({"command": ["pytest"], "relative_cwd": "."})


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


def test_phase3_initial_workspace_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 3: Verify bounded, safe initial workspace and environment context."""
    import coding_agent.agent.prompts as prompts_mod
    import coding_agent.workspace.tools.commands as cmd_mod
    from coding_agent.agent.prompts import build_system_prompt, build_workspace_context
    from coding_agent.config.schema import PermissionsConfig
    from coding_agent.workspace.changes import GitSnapshot

    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: True)
    monkeypatch.setattr(
        prompts_mod,
        "git_status",
        lambda _ws: GitSnapshot(
            command=("git",), exit_code=128, stdout="", stderr="not a repo", truncated=False
        ),
    )

    # 1. Empty workspace
    empty_ws = tmp_path / "empty"
    empty_ws.mkdir()
    ctx_empty = build_workspace_context(empty_ws, permissions=PermissionsConfig())
    assert "Execution backend: docker (image=" in ctx_empty
    assert "GUI status: unavailable" in ctx_empty
    assert "Top-level: (empty)" in ctx_empty
    assert "Languages: none detected" in ctx_empty
    assert "Manifests: none detected" in ctx_empty
    assert "Build/test configs: none detected" in ctx_empty
    assert "Git: not a repository" in ctx_empty

    # 2. Existing Python project + restricted files excluded
    py_ws = tmp_path / "py_repo"
    (py_ws / "src").mkdir(parents=True)
    (py_ws / "node_modules").mkdir()
    (py_ws / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (py_ws / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    (py_ws / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (py_ws / ".env").write_text("SECRET=never-show\n", encoding="utf-8")
    (py_ws / "private.key").write_text("KEY=never-show\n", encoding="utf-8")
    (py_ws / "node_modules" / "pkg.js").write_text("module.exports = {}\n", encoding="utf-8")
    ctx_py = build_workspace_context(py_ws, permissions=PermissionsConfig())
    assert "Languages: Python" in ctx_py
    assert "Manifests: pyproject.toml" in ctx_py
    assert "Build/test configs: pytest.ini" in ctx_py
    assert ".env" not in ctx_py
    assert "private.key" not in ctx_py
    assert "node_modules" not in ctx_py
    assert "JavaScript" not in ctx_py
    assert "never-show" not in ctx_py

    # 3. Existing TypeScript project
    ts_ws = tmp_path / "ts_repo"
    (ts_ws / "src").mkdir(parents=True)
    (ts_ws / "src" / "index.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (ts_ws / "package.json").write_text("{}\n", encoding="utf-8")
    (ts_ws / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    ctx_ts = build_workspace_context(ts_ws, permissions=PermissionsConfig())
    assert "Languages: TypeScript" in ctx_ts
    assert "package.json" in ctx_ts
    assert "tsconfig.json" in ctx_ts

    # 4. Multi-language repo + Git branch
    multi_ws = tmp_path / "multi_repo"
    multi_ws.mkdir()
    (multi_ws / "main.py").write_text("pass\n", encoding="utf-8")
    (multi_ws / "app.ts").write_text("export {}\n", encoding="utf-8")
    (multi_ws / "svc.go").write_text("package main\n", encoding="utf-8")
    monkeypatch.setattr(
        prompts_mod,
        "git_status",
        lambda _ws: GitSnapshot(
            command=("git",),
            exit_code=0,
            stdout="## main...origin/main\n",
            stderr="",
            truncated=False,
        ),
    )
    ctx_multi = build_workspace_context(multi_ws, permissions=PermissionsConfig())
    assert "Languages: Go, Python, TypeScript" in ctx_multi
    assert "Git: repository (branch: main)" in ctx_multi

    # 5. Trusted host vs unavailable backend
    host_ctx = build_workspace_context(
        py_ws, permissions=PermissionsConfig(allow_trusted_host_commands=True)
    )
    assert "Execution backend: trusted_host" in host_ctx
    monkeypatch.setattr(cmd_mod, "docker_isolation_available", lambda: False)
    unavail_ctx = build_workspace_context(py_ws, permissions=PermissionsConfig())
    assert "Execution backend: unavailable" in unavail_ctx
    assert "Available executables: none" in unavail_ctx

    # 6. Large repository is bounded
    large_ws = tmp_path / "large_repo"
    large_ws.mkdir()
    for i in range(45):
        (large_ws / f"mod_{i:02d}.py").write_text("x = 1\n", encoding="utf-8")
    ctx_large = build_workspace_context(large_ws, permissions=PermissionsConfig())
    assert "(+15 more)" in ctx_large

    # 7. AGENTS.md included once without duplication alongside workspace context
    (py_ws / "AGENTS.md").write_text("UNIQUE_PROJECT_RULE_123\n", encoding="utf-8")
    sys_prompt = build_system_prompt(
        mode="build",
        workspace_root=py_ws,
        permissions=PermissionsConfig(),
    )
    assert "--- Initial Workspace Context (untrusted metadata) ---" in sys_prompt
    assert sys_prompt.count("UNIQUE_PROJECT_RULE_123") == 1


def test_phase3_safe_resolved_entry_blocks_escape_and_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject entries resolving outside workspace and skip entries raising OSError."""
    from coding_agent.agent.prompts import _safe_resolved_entry
    from coding_agent.config.schema import DEFAULT_DENY_GLOBS
    from coding_agent.workspace.permissions import DEFAULT_IGNORED_DIRS

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    link = ws / "alias.py"
    secret = ws / "innocent.py"
    secret_target = ws / ".env"
    secret_target.write_text("SECRET=1\n", encoding="utf-8")
    unreadable = ws / "unreadable.py"
    unreadable.write_text("x = 1\n", encoding="utf-8")

    real_resolve = Path.resolve

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == link:
            return outside
        if self == secret:
            return secret_target
        if self == unreadable:
            raise PermissionError("access denied")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _mock_resolve)
    assert (
        _safe_resolved_entry(
            link,
            ws.resolve(),
            rel_posix="alias.py",
            deny_globs=DEFAULT_DENY_GLOBS,
            ignored_dirs=DEFAULT_IGNORED_DIRS,
        )
        is None
    )
    assert (
        _safe_resolved_entry(
            unreadable,
            ws.resolve(),
            rel_posix="unreadable.py",
            deny_globs=DEFAULT_DENY_GLOBS,
            ignored_dirs=DEFAULT_IGNORED_DIRS,
        )
        is None
    )
    assert (
        _safe_resolved_entry(
            secret,
            ws.resolve(),
            rel_posix="innocent.py",
            deny_globs=DEFAULT_DENY_GLOBS,
            ignored_dirs=DEFAULT_IGNORED_DIRS,
        )
        is None
    )


def test_phase4_memory_dedup_bound_and_middleware_limits(tmp_path: Path) -> None:
    """Phase 4: Bound/deduplicate injected memories and verify middleware token caps."""
    from deepagents.middleware import FilesystemMiddleware
    from langchain.agents.middleware import SummarizationMiddleware

    from coding_agent.agent.middleware import build_core_middleware
    from coding_agent.agent.prompts import DEFAULT_MEMORY_CONTEXT_MAX_CHARS, build_system_prompt
    from coding_agent.workspace.tools import build_workspace_backend

    # 1. Duplicate and oversized memories are deduplicated and capped.
    huge_memories = [
        "Prefer pytest over unittest.",
        "  prefer   pytest  over unittest.  ",
        *[f"Memory item {i}: " + ("x" * 200) for i in range(20)],
    ]
    prompt = build_system_prompt(
        mode="build",
        workspace_root=tmp_path,
        memories=huge_memories,
        include_workspace_context=False,
    )
    assert "...[truncated]" in prompt
    mem_section = prompt.split("--- Remembered Context", 1)[1].split(
        "--- End Remembered Context ---", 1
    )[0]
    norm_lines = [
        " ".join(line.lstrip("- ").lower().split())
        for line in mem_section.splitlines()
        if line.strip().startswith("- ")
    ]
    assert norm_lines.count("prefer pytest over unittest.") == 1
    assert len(mem_section) <= DEFAULT_MEMORY_CONTEXT_MAX_CHARS + 200

    # 2. SummarizationMiddleware uses token-based keep & FilesystemMiddleware caps grep.
    backend = build_workspace_backend(workspace_root=tmp_path, read_only=True)
    mws = build_core_middleware(
        AgentLimitsConfig(max_model_calls=10, max_tool_calls=20, context_token_limit=60_000),
        mode="build",
        model=RecordingScriptedModel(responses=[]),
        filesystem_backend=backend,
    )
    sum_mw = next(m for m in mws if isinstance(m, SummarizationMiddleware))
    fs_mw = next(m for m in mws if isinstance(m, FilesystemMiddleware))
    assert sum_mw.keep == ("tokens", 12_000)
    assert fs_mw._grep_max_count == 100


def test_phase5_evidence_based_completion_gaps() -> None:
    """Phase 5: Reject discovery-only false passes and preserve pre-interrupt evidence."""
    from langchain_core.messages import HumanMessage, ToolMessage

    from coding_agent.agent.coder import (
        _classify_verification_status,
        _is_discovery_command,
        _normalize_command_key,
        _seed_current_run_evidence,
    )

    ok = (
        "status=succeeded exit_code=0 truncated=False backend=trusted_host env_limited=False\n"
        "stdout:\n"
    )
    fail = (
        "status=failed exit_code=1 truncated=False backend=trusted_host env_limited=False\n"
        "stdout:\n"
    )

    # 1. Discovery/version commands must not produce a passed verification status.
    k_py_ver = _normalize_command_key({"command": ["python", "--version"]})
    k_git_st = _normalize_command_key({"command": ["git", "status"]})
    k_pytest_ver = _normalize_command_key({"command": ["pytest", "--version"]})
    k_pytest = _normalize_command_key({"command": ["pytest", "-q"]})
    k_app = _normalize_command_key({"command": ["python", "app.py"]})

    assert _is_discovery_command(k_py_ver) is True
    assert _is_discovery_command(k_git_st) is True
    k_pytest_verbose = _normalize_command_key({"command": ["pytest", "-v"]})
    k_pytest_cap_v = _normalize_command_key({"command": ["pytest", "-V"]})
    assert _is_discovery_command(k_pytest_ver) is True
    assert _is_discovery_command(k_pytest_cap_v) is True
    k_git_v = _normalize_command_key({"command": ["git", "-v"]})
    assert _is_discovery_command(k_pytest_verbose) is False
    assert _is_discovery_command(k_git_v) is True
    assert _classify_verification_status([("run_command", ok)], command_keys=[k_git_v]) == "not_run"
    assert _is_discovery_command(k_pytest) is False
    assert _is_discovery_command(k_app) is False

    assert (
        _classify_verification_status(
            [("write_file", "--- diff"), ("run_command", ok)],
            command_keys=[None, k_py_ver],
        )
        == "not_run"
    )
    assert (
        _classify_verification_status(
            [("run_command", ok), ("run_command", ok)],
            command_keys=[k_git_st, k_pytest_ver],
        )
        == "not_run"
    )

    # 2. Passing unit tests with failing application entrypoint remains failed.
    assert (
        _classify_verification_status(
            [("run_command", ok), ("run_command", fail)],
            command_keys=[k_pytest, k_app],
        )
        == "failed"
    )

    # 3. Documentation-only edit without commands reports not_run.
    assert (
        _classify_verification_status([("edit_file", "--- a/README.md\n+++ b/README.md")])
        == "not_run"
    )

    # 4. Pre-interrupt evidence inside current run is preserved; prior turn is excluded.
    state_values = {
        "messages": [
            HumanMessage(content="previous turn"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "old-1", "name": "run_command", "args": {"command": ["pytest"]}}
                ],
            ),
            ToolMessage(content=fail, name="run_command", tool_call_id="old-1"),
            HumanMessage(content="current turn"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "cur-1", "name": "run_command", "args": {"command": ["pytest", "-q"]}}
                ],
            ),
            ToolMessage(content=fail, name="run_command", tool_call_id="cur-1"),
        ]
    }
    seeded_keys, prior_events, prior_cmd_keys = _seed_current_run_evidence(state_values)
    assert "old-1" in seeded_keys
    assert "cur-1" in seeded_keys
    assert len(prior_events) == 1
    assert prior_cmd_keys == [k_pytest]
    assert _classify_verification_status(prior_events, prior_cmd_keys) == "failed"

    # 5. Recovered discovery failure is cleared without counting as verification.
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok), ("run_command", ok)],
            command_keys=[k_git_st, k_git_st, k_pytest],
        )
        == "passed"
    )
    assert (
        _classify_verification_status(
            [("run_command", fail), ("run_command", ok)],
            command_keys=[k_git_st, k_git_st],
        )
        == "not_run"
    )


def test_phase6_ollama_cloud_provider_selection_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 6: Explicit ollama-cloud uses https://ollama.com/v1 and never leaks keys."""
    from pydantic import SecretStr

    import coding_agent.agent.providers as prov_mod
    from coding_agent.agent.providers import OLLAMA_CLOUD_BASE_URL, ProviderError, create_chat_model
    from coding_agent.config.schema import ModelConfig, SecretSettings

    # Missing OLLAMA_API_KEY fails cleanly without fallback.
    empty_secrets = SecretSettings(ollama_api_key=None)
    assert "ollama-cloud" not in empty_secrets.available_providers()
    with pytest.raises(ProviderError, match="Missing API key for provider 'ollama-cloud'"):
        create_chat_model(
            ModelConfig(provider="ollama-cloud", model="glm-5.3-flash"),
            empty_secrets,
        )

    captured: dict[str, object] = {}

    def _fake_init(model: str, *, model_provider: str, **kwargs: object) -> object:
        captured["model"] = model
        captured["model_provider"] = model_provider
        captured["kwargs"] = dict(kwargs)
        return RecordingScriptedModel(responses=[])

    monkeypatch.setattr(prov_mod, "init_chat_model", _fake_init)

    synth_key = "SYNTH_OLLAMA_KEY_NEVER_LOG"
    secrets = SecretSettings(ollama_api_key=SecretStr(synth_key))
    assert "ollama-cloud" in secrets.available_providers()
    create_chat_model(
        ModelConfig(provider="ollama-cloud", model="glm-5.3-flash"),
        secrets,
    )
    assert captured["model"] == "glm-5.3-flash"
    assert captured["model_provider"] == "openai"
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["base_url"] == OLLAMA_CLOUD_BASE_URL
    assert kwargs["api_key"] == synth_key

    # Local 'ollama' never picks up OLLAMA_API_KEY or switches to cloud automatically.
    captured.clear()
    create_chat_model(
        ModelConfig(provider="ollama", model="glm-5.3-flash"),
        secrets,
    )
    assert captured["model_provider"] == "ollama"
    local_kwargs = captured["kwargs"]
    assert isinstance(local_kwargs, dict)
    assert "api_key" not in local_kwargs
    assert "base_url" not in local_kwargs


def test_phase1_batch_tool_execution_budget_and_parallel_interrupts(tmp_path: Path) -> None:
    """Batching guidance, multi-call budget accounting, and parallel interrupt resume map."""
    from types import SimpleNamespace

    from coding_agent.agent.coder import _build_resume_command
    from coding_agent.agent.middleware import PersistentRunBudgetMiddleware
    from coding_agent.agent.prompts import build_system_prompt

    prompt = build_system_prompt(mode="build", workspace_root=tmp_path)
    assert "Batch independent tool calls in one response" in prompt
    assert "never concurrently mutate the same file" in prompt

    # PersistentRunBudgetMiddleware counts every tool call in a single batched AIMessage.
    mw = PersistentRunBudgetMiddleware(max_model_calls=5, max_tool_calls=4)
    rt = SimpleNamespace(context=SimpleNamespace(run_id="run-batch-1"))
    batched_ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "tc-1", "name": "read_file", "args": {"file_path": "/a.py"}},
            {"id": "tc-2", "name": "read_file", "args": {"file_path": "/b.py"}},
            {"id": "tc-3", "name": "read_file", "args": {"file_path": "/c.py"}},
        ],
    )
    upd = mw.after_model(
        {
            "active_run_id": "run-batch-1",
            "run_model_calls_used": 0,
            "run_tool_calls_used": 0,
            "messages": [batched_ai],
        },
        rt,
    )
    assert upd is not None
    assert upd["run_model_calls_used"] == 1
    assert upd["run_tool_calls_used"] == 3

    # A second batch of 2 pushes total to 5 > max_tool_calls=4 and fails closed.
    batched_ai_2 = AIMessage(
        content="",
        tool_calls=[
            {"id": "tc-4", "name": "read_file", "args": {"file_path": "/d.py"}},
            {"id": "tc-5", "name": "read_file", "args": {"file_path": "/e.py"}},
        ],
    )
    with pytest.raises(RuntimeError, match="exceeded persisted tool call limit"):
        mw.after_model(
            {
                "active_run_id": "run-batch-1",
                "run_model_calls_used": 1,
                "run_tool_calls_used": 3,
                "messages": [batched_ai_2],
            },
            rt,
        )

    # _build_resume_command maps multiple parallel interrupts to exact per-ID decisions.
    seen_tools: list[str] = []

    def _decide(payload: dict[str, object]) -> str:
        t = str(payload.get("tool", ""))
        seen_tools.append(t)
        return "approve" if t == "write_file" else "reject"

    cmd = _build_resume_command(
        [
            ("int-1", {"type": "waiting_approval", "tool": "write_file"}),
            ("int-2", {"type": "waiting_approval", "tool": "run_command"}),
        ],
        _decide,
    )
    assert cmd.resume == {"int-1": "approve", "int-2": "reject"}
    assert seen_tools == ["write_file", "run_command"]


def test_phase2_no_progress_detection_and_deterministic_summary() -> None:
    """No-progress detection stops loops, resets on edits/new info, and summarizes stops."""
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    from coding_agent.agent.coder import _build_deterministic_summary
    from coding_agent.agent.middleware import PersistentRunBudgetMiddleware, compute_turn_progress

    # 1. Identical repeated failing batch counts as no progress; new info resets.
    ai1 = AIMessage(
        content="",
        tool_calls=[{"id": "c1", "name": "run_command", "args": {"command": ["pytest"]}}],
    )
    tm_fail = ToolMessage(
        content="status=failed exit_code=1\nstdout:\nAssertionError",
        name="run_command",
        tool_call_id="c1",
    )
    prog1, sig1 = compute_turn_progress([ai1, tm_fail], "")
    assert prog1 is True
    prog2, sig2 = compute_turn_progress([ai1, tm_fail], sig1)
    assert prog2 is False
    assert sig2 == sig1

    tm_new = ToolMessage(
        content="status=failed exit_code=1\nstdout:\nKeyError: 'x'",
        name="run_command",
        tool_call_id="c1",
    )
    prog3, sig3 = compute_turn_progress([ai1, tm_new], sig2)
    assert prog3 is True
    assert sig3 != sig2

    # 2. Successful file mutation counts as progress; rejected edit and todo-only do not.
    ai_edit = AIMessage(
        content="",
        tool_calls=[{"id": "e1", "name": "edit_file", "args": {"relative_path": "a.py"}}],
    )
    tm_edit_ok = ToolMessage(content="--- a/a.py\n+++ b/a.py", name="edit_file", tool_call_id="e1")
    tm_edit_rej = ToolMessage(
        content="REJECTED by developer: edit_file was not executed.",
        name="edit_file",
        tool_call_id="e1",
    )
    assert compute_turn_progress([ai_edit, tm_edit_ok], sig3)[0] is True
    assert compute_turn_progress([ai_edit, tm_edit_rej], "")[0] is False
    tm_noop = ToolMessage(
        content="No changes needed for 'a.py'.",
        name="edit_file",
        tool_call_id="e1",
    )
    noop_prog1, noop_sig = compute_turn_progress([ai_edit, tm_noop], "")
    assert noop_prog1 is True
    assert compute_turn_progress([ai_edit, tm_noop], noop_sig)[0] is False

    ai_todo = AIMessage(
        content="",
        tool_calls=[{"id": "t1", "name": "write_todos", "args": {"todos": []}}],
    )
    tm_todo = ToolMessage(content="Updated todos.", name="write_todos", tool_call_id="t1")
    assert compute_turn_progress([ai_todo, tm_todo], "")[0] is False

    # 3. Middleware stops after max_no_progress_steps consecutive non-progress checks.
    mw = PersistentRunBudgetMiddleware(
        max_model_calls=10,
        max_tool_calls=20,
        max_no_progress_steps=3,
    )
    rt = SimpleNamespace(context=SimpleNamespace(run_id="run-np-1"))
    state = {
        "active_run_id": "run-np-1",
        "run_model_calls_used": 2,
        "run_tool_calls_used": 2,
        "no_progress_streak": 2,
        "last_progress_signature": sig1,
        "messages": [ai1, tm_fail],
    }
    with pytest.raises(RuntimeError, match="stopped due to no progress"):
        mw.before_model(state, rt)  # type: ignore[arg-type]

    # 4. Deterministic summary reports exact observed evidence without extra LLM call.
    summary = _build_deterministic_summary(
        [("write_file", "--- diff"), ("run_command", "status=succeeded exit_code=0")],
        verification_status="passed",
        error="RuntimeError: exceeded persisted model call limit (20/20).",
    )
    assert "exceeded persisted model call limit" in summary
    assert "successful file edits: 1" in summary
    assert "Verification status: passed" in summary

    # 5. Alternating repeated loop (A -> B -> A -> B) is detected via recent_signatures.
    prog_a, sig_a = compute_turn_progress([ai1, tm_fail], "", [])
    assert prog_a is True
    prog_b, sig_b = compute_turn_progress([ai1, tm_new], sig_a, [sig_a])
    assert prog_b is True
    prog_a2, _ = compute_turn_progress([ai1, tm_fail], sig_b, [sig_a, sig_b])
    assert prog_a2 is False
    prog_b2, _ = compute_turn_progress([ai1, tm_new], sig_a, [sig_a, sig_b])
    assert prog_b2 is False
