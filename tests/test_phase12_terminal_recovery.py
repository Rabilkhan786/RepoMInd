"""Focused Phase 12 tests for Rich terminal rendering and safe session recovery."""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console

from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
from coding_agent.storage.file_history import FileHistoryService
from coding_agent.storage.receipts import ReceiptService
from coding_agent.terminal import (
    SessionSwitcher,
    SessionSwitchError,
    render_diff,
    render_recovery_report,
    render_status_panel,
    render_todos,
    render_tool_event,
)


def test_rich_terminal_renderers_produce_clean_output(tmp_path: Path) -> None:
    """Confirm status, tool, todo, diff, and recovery helpers render without errors."""
    console = Console(record=True, width=100)
    render_status_panel(
        console,
        workspace_root=tmp_path,
        session_id="sess-1",
        model_id="openai:gpt-4o-mini",
        mode="plan",
        active_command="/review",
    )
    render_tool_event(console, tool_name="read_file", status="succeeded", summary="auth.py")
    render_todos(
        console,
        [
            {"status": "completed", "content": "Inspect code"},
            {"status": "pending", "content": "Run tests"},
        ],
    )
    render_diff(console, "--- a/x.py\n+++ b/x.py\n-x = 1\n+x = 2\n", title="x.py")
    render_recovery_report(
        console,
        active_run_id="run-1",
        active_status="uncertain",
        uncertain_tool_ids=["t-1"],
        pending_file_history_ids=["fh-1"],
    )
    text = console.export_text()
    assert "openai:gpt-4o-mini" in text
    assert "/review" in text
    assert "read_file" in text
    assert "Inspect code" in text
    assert "+x = 2" in text
    assert "uncertain" in text


@pytest.mark.asyncio
async def test_session_switcher_blocks_unsafe_switch_and_reports_recovery(tmp_path: Path) -> None:
    """Prevent session/mode/model switches during unresolved runs and allow when clean."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "repo"
    ws_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        switcher = SessionSwitcher(db)

        ws = await sessions.get_or_create_workspace(ws_path)
        s1 = await sessions.create_session(
            workspace_id=ws.id, title="S1", model="openai:gpt-4o-mini", mode="ask"
        )
        s2 = await sessions.create_session(
            workspace_id=ws.id, title="S2", model="openai:gpt-4o-mini", mode="ask"
        )

        # Clean workspace allows switching.
        assert (await switcher.inspect_recovery(ws.id)).is_clean
        selected = await switcher.switch_session(workspace_id=ws.id, target_session_id=s2.id)
        assert selected.id == s2.id

        # Start a run with an uncertain tool and pending file history -> switches blocked.
        run, claim = await sessions.start_run(
            session_id=s1.id,
            workspace_id=ws.id,
            model="openai:gpt-4o-mini",
            mode="build",
            config_hash=compute_config_hash({"mode": "build"}),
        )
        op = await receipts.record_proposal(
            run_id=run.id,
            tool_call_id="u-1",
            tool_name="run_command",
            arguments={"cmd": ["pytest"]},
        )
        await receipts.transition_tool(tool_execution_id=op.id, new_status="uncertain")
        await history.record_pending(
            tool_execution_id=op.id,
            relative_path="a.py",
            action="edit",
            before_bytes=b"old",
            expected_after_bytes=b"new",
        )
        await sessions.transition_run(
            claim=claim, new_status="waiting_approval", release_claim=True
        )

        report = await switcher.inspect_recovery(ws.id)
        assert not report.is_clean
        assert report.active_run_id == run.id
        assert report.active_status == "waiting_approval"
        assert len(report.uncertain_tool_ids) == 1
        assert len(report.pending_file_history_ids) == 1

        with pytest.raises(SessionSwitchError, match="Cannot switch sessions"):
            await switcher.switch_session(workspace_id=ws.id, target_session_id=s2.id)
        with pytest.raises(SessionSwitchError, match="Cannot switch modes"):
            await switcher.switch_mode(workspace_id=ws.id, session_id=s1.id, new_mode="plan")
        with pytest.raises(SessionSwitchError, match="Cannot switch models"):
            await switcher.switch_model(
                workspace_id=ws.id, session_id=s1.id, new_model="anthropic:claude-test"
            )

        # After resolving the run cleanly, switching works again.
        claim2 = await sessions.claim_run(
            run_id=run.id, expected_config_hash=compute_config_hash({"mode": "build"})
        )
        await db.connection.execute(
            "UPDATE tool_executions SET status = 'failed' WHERE id = ?", (op.id,)
        )
        await db.connection.execute(
            "UPDATE file_history SET status = 'failed' WHERE tool_execution_id = ?", (op.id,)
        )
        await sessions.transition_run(claim=claim2, new_status="succeeded", release_claim=True)
        await switcher.switch_mode(workspace_id=ws.id, session_id=s1.id, new_mode="plan")
        reloaded = await sessions.get_session(s1.id, workspace_id=ws.id)
        assert reloaded is not None and reloaded.mode == "plan"


@pytest.mark.asyncio
async def test_build_mode_tools_approval_reject_and_approve_flow(tmp_path: Path) -> None:
    """Verify Build-mode write/edit/command tools gate on approval interrupts."""
    from collections.abc import Iterator
    from typing import Any

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from coding_agent.agent import build_coder_agent, run_agent_turn
    from coding_agent.config.schema import AgentLimitsConfig, PermissionsConfig
    from coding_agent.storage import MessageService, init_checkpoint_db_path

    class _Scripted(BaseChatModel):
        responses: list[AIMessage]
        idx: int = 0

        @property
        def _llm_type(self) -> str:
            return "build-test-scripted"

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
            msg = (
                self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                .generations[0]
                .message
            )
            assert isinstance(msg, AIMessage)
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls, id=msg.id)
            )

    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    sample = ws_path / "app.py"
    sample.write_text("value = 1\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    app_db = data_dir / "application.sqlite3"
    cp_db = init_checkpoint_db_path(data_dir)
    perms = PermissionsConfig(edit_policy="ask", command_policy="ask")

    async with (
        ApplicationDatabase(app_db) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db)) as cp,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id, title="Build mode", model="openai:gpt-4o-mini", mode="build"
        )

        # Ask mode must NOT expose Build-mode tools.
        ask_agent = build_coder_agent(
            model=_Scripted(responses=[AIMessage(content="ok")]),
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            permissions=perms,
            receipts=receipts,
            history=history,
        )
        ask_tools = ask_agent.nodes["tools"].bound.tools_by_name
        assert {"write_file", "edit_file", "run_command"}.isdisjoint(ask_tools)

        # Reject path: file stays unchanged.
        rej_agent = build_coder_agent(
            model=_Scripted(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "edit_file",
                                "args": {
                                    "relative_path": "app.py",
                                    "old_text": "value = 1",
                                    "new_text": "value = 99",
                                },
                                "id": "e-rej",
                            }
                        ],
                    ),
                    AIMessage(content="Skipped edit."),
                ]
            ),
            mode="build",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="build"),
            checkpointer=cp,
            permissions=perms,
            receipts=receipts,
            history=history,
        )
        assert {"write_file", "edit_file", "run_command"}.issubset(
            rej_agent.nodes["tools"].bound.tools_by_name
        )
        r_rej = await run_agent_turn(
            agent=rej_agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="openai:gpt-4o-mini",
            mode="build",
            display_user_text="Edit value to 99",
            on_interrupt=lambda _payload: "reject",
        )
        assert r_rej.run.status == "succeeded"
        assert sample.read_text(encoding="utf-8") == "value = 1\n"

        # Approve path: edit applies and returns a real unified diff.
        ok_agent = build_coder_agent(
            model=_Scripted(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "edit_file",
                                "args": {
                                    "relative_path": "app.py",
                                    "old_text": "value = 1",
                                    "new_text": "value = 42",
                                },
                                "id": "e-ok",
                            }
                        ],
                    ),
                    AIMessage(content="Updated to 42."),
                ]
            ),
            mode="build",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="build"),
            checkpointer=cp,
            permissions=perms,
            receipts=receipts,
            history=history,
        )
        r_ok = await run_agent_turn(
            agent=ok_agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="openai:gpt-4o-mini",
            mode="build",
            display_user_text="Edit value to 42",
            on_interrupt=lambda _payload: "approve",
        )
        assert r_ok.run.status == "succeeded"
        assert sample.read_text(encoding="utf-8") == "value = 42\n"
        assert any("+value = 42" in out for name, out in r_ok.tool_events if name == "edit_file")
        # Bug 1 regression: approval resume reuses runtime.tool_call_id (no duplicate row).
        cur = await db.connection.execute(
            "SELECT COUNT(*) FROM tool_executions WHERE run_id = ? AND tool_name = 'edit_file'",
            (r_ok.run.id,),
        )
        cnt = await cur.fetchone()
        assert cnt is not None and int(cnt[0]) == 1

        # Build mode exposes write_file, apply_patch, and run_command.
        full_tools = ok_agent.nodes["tools"].bound.tools_by_name
        assert {"write_file", "edit_file", "apply_patch", "run_command"}.issubset(full_tools)

        # Invoke write_file, apply_patch (replace_all=True), and run_command through the agent.
        cmd_perms = PermissionsConfig(
            edit_policy="ask",
            command_policy="ask",
            allow_trusted_host_commands=True,
        )
        wp_agent = build_coder_agent(
            model=_Scripted(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_file",
                                "args": {"relative_path": "notes.txt", "content": "foo\nfoo\n"},
                                "id": "w-1",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "apply_patch",
                                "args": {
                                    "patch": (
                                        "--- a/notes.txt\n"
                                        "+++ b/notes.txt\n"
                                        "@@ -1,2 +1,2 @@\n"
                                        "-foo\n"
                                        "-foo\n"
                                        "+bar\n"
                                        "+bar\n"
                                    ),
                                },
                                "id": "p-1",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "run_command",
                                "args": {"command": ["bash", "-c", "echo nope"]},
                                "id": "c-bad",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "run_command",
                                "args": {"command": ["python", "-c", "print('hello-cmd')"]},
                                "id": "c-ok",
                            }
                        ],
                    ),
                    AIMessage(content="All build tools verified."),
                ]
            ),
            mode="build",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="build"),
            checkpointer=cp,
            permissions=cmd_perms,
            receipts=receipts,
            history=history,
        )
        r_build = await run_agent_turn(
            agent=wp_agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="openai:gpt-4o-mini",
            mode="build",
            display_user_text="Write, patch, and run command",
            on_interrupt=lambda _payload: "approve",
        )
        assert r_build.run.status == "succeeded"
        assert (ws_path / "notes.txt").read_text(encoding="utf-8") == "bar\nbar\n"
        assert any(name == "apply_patch" and "+bar" in out for name, out in r_build.tool_events)
        assert any(
            name == "run_command" and "DENIED:" in out and "Shell" in out
            for name, out in r_build.tool_events
        )
        assert any(
            name == "run_command" and "status=succeeded" in out and "hello-cmd" in out
            for name, out in r_build.tool_events
        )


def test_sec07_terminal_renderers_escape_untrusted_rich_markup(tmp_path: Path) -> None:
    """SEC-07: Untrusted Rich tags render literally without styling or MarkupError."""
    from unittest.mock import patch

    from coding_agent import cli as cli_mod

    payload = "[red]INJECTED[/red] [/]"

    c_tool = Console(record=True, width=120)
    render_tool_event(c_tool, tool_name="read_file", status="failed", summary=payload)
    tool_text = c_tool.export_text()
    assert "[red]INJECTED[/red]" in tool_text and "[/]" in tool_text

    c_todo = Console(record=True, width=120)
    render_todos(c_todo, [{"status": "pending", "content": payload}])
    todo_text = c_todo.export_text()
    assert "[red]INJECTED[/red]" in todo_text and "[/]" in todo_text

    c_status = Console(record=True, width=120)
    render_status_panel(
        c_status,
        workspace_root=tmp_path,
        session_id="s1",
        model_id="m1",
        mode="ask",
        active_command=payload,
    )
    status_text = c_status.export_text()
    assert "[red]INJECTED[/red]" in status_text and "[/]" in status_text

    c_approval = Console(record=True, width=120)
    with (
        patch.object(cli_mod, "console", c_approval),
        patch("coding_agent.cli.Prompt.ask", return_value="reject"),
    ):
        cli_mod.prompt_approval("write_file", {"content": payload}, "abcdef1234567890")
    approval_text = c_approval.export_text()
    assert "[red]INJECTED[/red]" in approval_text and "[/]" in approval_text

    c_clarify = Console(record=True, width=120)
    with (
        patch.object(cli_mod, "console", c_clarify),
        patch("coding_agent.cli.Prompt.ask", return_value="answer"),
    ):
        cli_mod.prompt_clarification(payload)
    clarify_text = c_clarify.export_text()
    assert "[red]INJECTED[/red]" in clarify_text and "[/]" in clarify_text


@pytest.mark.asyncio
async def test_bug16_session_switcher_blocks_unresolved_tool_receipts(tmp_path: Path) -> None:
    """BUG-16: Block mode/session switching when uncertain tool receipts remain."""
    db_path = tmp_path / "app.sqlite3"
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(tmp_path)
        s1 = await sessions.create_session(workspace_id=ws.id, title="s1", model="m", mode="ask")
        run, claim = await sessions.start_run(
            session_id=s1.id,
            workspace_id=ws.id,
            model="m",
            mode="ask",
            config_hash=compute_config_hash({"mode": "ask"}),
        )
        op = await receipts.record_proposal(
            run_id=run.id, tool_call_id="u1", tool_name="run_command", arguments={}
        )
        await receipts.transition_tool(tool_execution_id=op.id, new_status="uncertain")
        await sessions.transition_run(claim=claim, new_status="failed", release_claim=True)

        switcher = SessionSwitcher(db)
        with pytest.raises(SessionSwitchError, match="uncertain"):
            await switcher.switch_mode(workspace_id=ws.id, session_id=s1.id, new_mode="build")


@pytest.mark.asyncio
async def test_seq3_resume_agent_turn_resumes_waiting_input_without_new_run(
    tmp_path: Path,
) -> None:
    """Seq 3 (BUG-04): Claim waiting run and resume ask_user checkpoint with no duplicate run."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    class _LocalScripted(BaseChatModel):
        responses: list[AIMessage]
        idx: int = 0

        @property
        def _llm_type(self) -> str:
            return "local-scripted"

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):  # type: ignore[no-untyped-def]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            msg = self.responses[min(self.idx, len(self.responses) - 1)]
            self.idx += 1
            return ChatResult(generations=[ChatGeneration(message=msg)])

    from coding_agent.agent.coder import build_coder_agent, resume_agent_turn, run_agent_turn
    from coding_agent.config.schema import AgentLimitsConfig
    from coding_agent.storage.messages import MessageService

    app_db = tmp_path / "app.sqlite3"
    cp_db = tmp_path / "cp.sqlite3"
    ws_path = tmp_path / "ws"
    ws_path.mkdir()

    model = _LocalScripted(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "ask-1",
                        "name": "ask_user",
                        "args": {"question": "Which module?"},
                    }
                ],
            ),
            AIMessage(content="Got it, inspecting auth."),
        ]
    )
    async with (
        ApplicationDatabase(app_db) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db)) as cp,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id, title="resume", model="m", mode="ask"
        )
        agent = build_coder_agent(
            model=model,
            mode="ask",
            workspace_root=ws_path,
            limits=AgentLimitsConfig(mode="ask"),
            checkpointer=cp,
        )
        first = await run_agent_turn(
            agent=agent,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="m",
            mode="ask",
            display_user_text="Need help",
            on_interrupt=None,
        )
        assert first.run.status == "waiting_input"
        assert first.run.owner_token is None

        resumed = await resume_agent_turn(
            agent=agent,
            sessions=sessions,
            messages=messages,
            run_id=first.run.id,
            expected_config_hash=first.run.config_hash,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            mode="ask",
            on_interrupt=lambda payload: "auth",
        )
        assert resumed.run.id == first.run.id
        assert resumed.run.status == "succeeded"
        assert "auth" in resumed.assistant_text
        cur = await db.connection.execute(
            "SELECT COUNT(*) FROM runs WHERE session_id = ?", (sess.id,)
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == 1


@pytest.mark.asyncio
async def test_seq3_persistent_run_budget_survives_restart_and_resets_new_run(
    tmp_path: Path,
) -> None:
    """Persist per-run model/tool budgets across restart and reset on a new run."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from coding_agent.agent.coder import build_coder_agent, resume_agent_turn, run_agent_turn
    from coding_agent.config.schema import AgentLimitsConfig
    from coding_agent.storage.messages import MessageService

    class _LocalScripted(BaseChatModel):
        responses: list[AIMessage]
        idx: int = 0

        @property
        def _llm_type(self) -> str:
            return "budget-scripted"

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):  # type: ignore[no-untyped-def]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            msg = self.responses[min(self.idx, len(self.responses) - 1)]
            self.idx += 1
            return ChatResult(generations=[ChatGeneration(message=msg)])

    app_db = tmp_path / "app.sqlite3"
    cp_db = tmp_path / "cp.sqlite3"
    ws_path = tmp_path / "ws"
    ws_path.mkdir()
    limits = AgentLimitsConfig(mode="ask", max_model_calls=1, max_tool_calls=5)

    # Process 1: model call #1 pauses on ask_user (budget now 1/1 used and checkpointed).
    async with (
        ApplicationDatabase(app_db) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db)) as cp,
    ):
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id, title="budget", model="m", mode="ask"
        )
        agent1 = build_coder_agent(
            model=_LocalScripted(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "a1", "name": "ask_user", "args": {"question": "Which?"}}
                        ],
                    )
                ]
            ),
            mode="ask",
            workspace_root=ws_path,
            limits=limits,
            checkpointer=cp,
        )
        first = await run_agent_turn(
            agent=agent1,
            sessions=sessions,
            messages=messages,
            workspace_id=ws.id,
            workspace_root=ws_path,
            session_id=sess.id,
            model_id="m",
            mode="ask",
            display_user_text="Start",
            on_interrupt=None,
        )
        assert first.run.status == "waiting_input"
        run1_id = first.run.id
        run1_hash = first.run.config_hash
        ws_id = ws.id
        sess_id = sess.id

    # Process 2 (simulated restart with brand-new DB & checkpointer & agent):
    # Resuming run1 must fail because its persisted model budget (1/1) is already exhausted.
    async with (
        ApplicationDatabase(app_db) as db2,
        AsyncSqliteSaver.from_conn_string(str(cp_db)) as cp2,
    ):
        sessions2 = SessionService(db2)
        messages2 = MessageService(db2)
        agent2 = build_coder_agent(
            model=_LocalScripted(responses=[AIMessage(content="Should not run")]),
            mode="ask",
            workspace_root=ws_path,
            limits=limits,
            checkpointer=cp2,
        )
        resumed = await resume_agent_turn(
            agent=agent2,
            sessions=sessions2,
            messages=messages2,
            run_id=run1_id,
            expected_config_hash=run1_hash,
            workspace_id=ws_id,
            workspace_root=ws_path,
            session_id=sess_id,
            mode="ask",
            on_interrupt=lambda _p: "auth",
            limits=limits,
        )
        assert resumed.run.status == "failed"
        assert resumed.error is not None and "model call limit" in resumed.error

        # Independent NEW run on the SAME session/thread gets a fresh budget and succeeds.
        agent3 = build_coder_agent(
            model=_LocalScripted(responses=[AIMessage(content="Fresh budget succeeded.")]),
            mode="ask",
            workspace_root=ws_path,
            limits=limits,
            checkpointer=cp2,
        )
        second = await run_agent_turn(
            agent=agent3,
            sessions=sessions2,
            messages=messages2,
            workspace_id=ws_id,
            workspace_root=ws_path,
            session_id=sess_id,
            model_id="m",
            mode="ask",
            display_user_text="New independent question",
        )
        assert second.run.status == "succeeded"
        assert "Fresh budget succeeded." in second.assistant_text
