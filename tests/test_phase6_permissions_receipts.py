"""Focused Phase 6 tests for permissions, approvals, clarification, and receipts."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command, interrupt

from coding_agent.config.schema import PermissionsConfig
from coding_agent.storage import (
    ApplicationDatabase,
    SessionService,
    compute_config_hash,
    init_checkpoint_db_path,
)
from coding_agent.storage.receipts import ReceiptConflictError, ReceiptService
from coding_agent.workspace.permissions import (
    PermissionError,
    PermissionPolicy,
    compute_arguments_hash,
    sanitize_arguments,
)


class ScriptedModel(BaseChatModel):
    """Minimal offline chat model for Phase 6 interrupt/resume tests."""

    responses: list[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        """Return a stable identifier."""
        return "phase6-scripted-model"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ScriptedModel:
        """Accept tool bindings unchanged."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Return next scripted AI message."""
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
        """Yield a single scripted chunk."""
        msg = (
            self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            .generations[0]
            .message
        )
        assert isinstance(msg, AIMessage)
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls, id=msg.id)
        )


def test_permission_policy_precedence_and_revalidation() -> None:
    """Enforce deny > ask > allow and reject altered arguments on revalidation."""
    policy = PermissionPolicy(PermissionsConfig(edit_policy="ask", command_policy="ask"))

    # Read-only allowed in ask/plan/build.
    assert (
        policy.evaluate(mode="ask", tool_name="read_file", arguments={"path": "a.py"}).decision
        == "allow"
    )
    # Mutating tool hard-denied in ask/plan, asks in build.
    assert (
        policy.evaluate(mode="ask", tool_name="edit_file", arguments={"path": "a.py"}).decision
        == "deny"
    )
    assert (
        policy.evaluate(
            mode="plan", tool_name="run_command", arguments={"cmd": ["pytest"]}
        ).decision
        == "deny"
    )

    ev = policy.evaluate(
        mode="build", tool_name="edit_file", arguments={"path": "a.py", "text": "v1"}
    )
    assert ev.decision == "ask"

    # Exact approved args pass revalidation.
    policy.revalidate(
        mode="build",
        tool_name="edit_file",
        arguments={"path": "a.py", "text": "v1"},
        expected_arguments_hash=ev.arguments_hash,
        developer_decision="approve",
    )
    # Missing approval rejected.
    with pytest.raises(PermissionError, match="explicit developer approval"):
        policy.revalidate(
            mode="build",
            tool_name="edit_file",
            arguments={"path": "a.py", "text": "v1"},
            expected_arguments_hash=ev.arguments_hash,
            developer_decision="reject",
        )
    # Altered arguments rejected even with developer approval.
    with pytest.raises(PermissionError, match="fingerprint mismatch"):
        policy.revalidate(
            mode="build",
            tool_name="edit_file",
            arguments={"path": "a.py", "text": "v2-tampered"},
            expected_arguments_hash=ev.arguments_hash,
            developer_decision="approve",
        )
    # Secret-like keys are redacted recursively (including lists, tuples, camelCase, hyphens).
    sanitized = sanitize_arguments(
        {
            "path": "a.py",
            "api_key": "sk-secret",
            "apiKey": "sk-camel",
            "access-token": "tok-hyphen",
            "items": [{"accessToken": "tok-nested", "name": "ok"}],
            "pair": ({"password": "pw"}, "plain"),
        }
    )
    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["apiKey"] == "[REDACTED]"
    assert sanitized["access-token"] == "[REDACTED]"
    assert sanitized["items"] == [{"accessToken": "[REDACTED]", "name": "ok"}]
    assert sanitized["pair"] == ({"password": "[REDACTED]"}, "plain")


@pytest.mark.asyncio
async def test_receipts_idempotency_conflict_and_policy_deny_immutability(tmp_path: Path) -> None:
    """Reject replayed ID conflicts and prevent developer overriding hard policy deny."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "repo"
    ws_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Receipts test",
            model="openai:gpt-4o-mini",
            mode="ask",
        )
        cfg_hash = compute_config_hash({"mode": "ask"})
        run, _ = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="openai:gpt-4o-mini",
            mode="ask",
            config_hash=cfg_hash,
        )

        args = {"path": "auth.py"}
        p1 = await receipts.record_proposal(
            run_id=run.id,
            tool_call_id="tc-1",
            tool_name="edit_file",
            arguments=args,
        )
        # Exact replay returns the same receipt ID.
        p1_again = await receipts.record_proposal(
            run_id=run.id,
            tool_call_id="tc-1",
            tool_name="edit_file",
            arguments=args,
        )
        assert p1_again.id == p1.id

        # Altered arguments for same tool_call_id rejected.
        with pytest.raises(ReceiptConflictError, match="conflicting tool or arguments"):
            await receipts.record_proposal(
                run_id=run.id,
                tool_call_id="tc-1",
                tool_name="edit_file",
                arguments={"path": "other.py"},
            )

        # Hard policy deny cannot be overridden by developer approve.
        await receipts.record_decision(
            tool_execution_id=p1.id,
            arguments_hash=p1.arguments_hash,
            decision="deny",
            decision_source="policy",
            reason="Ask mode denies edit_file",
        )
        with pytest.raises(ReceiptConflictError, match="cannot override a hard policy denial"):
            await receipts.record_decision(
                tool_execution_id=p1.id,
                arguments_hash=p1.arguments_hash,
                decision="approve",
                decision_source="developer",
            )

        # Decision with wrong argument hash rejected.
        with pytest.raises(ReceiptConflictError, match="arguments_hash does not match"):
            await receipts.record_decision(
                tool_execution_id=p1.id,
                arguments_hash=compute_arguments_hash({"path": "wrong.py"}),
                decision="reject",
                decision_source="developer",
            )


@pytest.mark.asyncio
async def test_approval_reject_restart_resume_and_clarification_separation(
    tmp_path: Path,
) -> None:
    """Persist waiting_approval and waiting_input across restart with exact scope."""
    app_db_path = tmp_path / "application.sqlite3"
    cp_db_path = init_checkpoint_db_path(tmp_path)
    ws_path = tmp_path / "repo"
    ws_path.mkdir()
    effects: list[str] = []

    @tool
    def guarded_action(target: str) -> str:
        """Restricted fixture action requiring explicit approval."""
        decision = interrupt(
            {"type": "waiting_approval", "tool": "guarded_action", "target": target}
        )
        if decision != "approve":
            return f"rejected:{target}"
        effects.append(target)
        return f"executed:{target}"

    @tool
    def ask_user(question: str) -> str:
        """Pause for developer clarification (never grants approval)."""
        answer = interrupt({"type": "waiting_input", "question": question})
        return f"clarified:{answer}"

    # 1) Approval flow: pause -> restart -> approve -> executes exactly once.
    cfg_approve: RunnableConfig = {"configurable": {"thread_id": "sess-approve"}}
    async with (
        ApplicationDatabase(app_db_path) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer,
    ):
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        sess = await sessions.create_session(
            workspace_id=ws.id,
            title="Approve",
            model="openai:gpt-4o-mini",
            mode="build",
        )
        cfg_hash = compute_config_hash({"mode": "build"})
        run, claim = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="openai:gpt-4o-mini",
            mode="build",
            config_hash=cfg_hash,
        )
        op = await receipts.record_proposal(
            run_id=run.id,
            tool_call_id="call-act-1",
            tool_name="guarded_action",
            arguments={"target": "demo.py"},
        )
        await receipts.transition_tool(tool_execution_id=op.id, new_status="waiting_approval")
        await sessions.transition_run(
            claim=claim, new_status="waiting_approval", release_claim=True
        )

        agent = create_agent(
            model=ScriptedModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "guarded_action",
                                "args": {"target": "demo.py"},
                                "id": "call-act-1",
                            }
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            ),
            tools=[guarded_action, ask_user],
            checkpointer=checkpointer,
        )
        paused = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Act on demo.py"}]},
            config=cfg_approve,
        )
        assert paused["__interrupt__"][0].value["type"] == "waiting_approval"
        assert effects == []
        run_id = run.id
        op_id = op.id

    # Reopen (restart), persist approval, claim run, resume.
    async with (
        ApplicationDatabase(app_db_path) as db,
        AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer,
    ):
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        claim2 = await sessions.claim_run(run_id=run_id, expected_config_hash=cfg_hash)
        op_reloaded = await receipts.get_root_tool(run_id=run_id, tool_call_id="call-act-1")
        assert op_reloaded is not None and op_reloaded.id == op_id
        await receipts.record_decision(
            tool_execution_id=op_id,
            arguments_hash=op_reloaded.arguments_hash,
            decision="approve",
            decision_source="developer",
        )
        agent2 = create_agent(
            model=ScriptedModel(responses=[AIMessage(content="Done.")]),
            tools=[guarded_action, ask_user],
            checkpointer=checkpointer,
        )
        resumed = await agent2.ainvoke(Command(resume="approve"), config=cfg_approve)
        assert effects == ["demo.py"]
        assert any(
            isinstance(m, ToolMessage) and m.content == "executed:demo.py"
            for m in resumed["messages"]
        )
        await receipts.transition_tool(
            tool_execution_id=op_id, new_status="succeeded", result="executed:demo.py"
        )
        await sessions.transition_run(claim=claim2, new_status="succeeded", release_claim=True)

    # 2) Rejection flow: never executes side effect.
    cfg_reject: RunnableConfig = {"configurable": {"thread_id": "sess-reject"}}
    async with AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer:
        agent_rej = create_agent(
            model=ScriptedModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "guarded_action",
                                "args": {"target": "blocked.py"},
                                "id": "call-act-2",
                            }
                        ],
                    ),
                    AIMessage(content="Rejected."),
                ]
            ),
            tools=[guarded_action, ask_user],
            checkpointer=checkpointer,
        )
        await agent_rej.ainvoke(
            {"messages": [{"role": "user", "content": "Act on blocked.py"}]},
            config=cfg_reject,
        )
        res_rej = await agent_rej.ainvoke(Command(resume="reject"), config=cfg_reject)
        assert "blocked.py" not in effects
        assert any(
            isinstance(m, ToolMessage) and m.content == "rejected:blocked.py"
            for m in res_rej["messages"]
        )

    # 3) Clarification (waiting_input) is distinct from approval.
    cfg_ask: RunnableConfig = {"configurable": {"thread_id": "sess-clarify"}}
    async with AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer:
        agent_ask = create_agent(
            model=ScriptedModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "ask_user",
                                "args": {"question": "Which branch?"},
                                "id": "call-ask-1",
                            }
                        ],
                    ),
                    AIMessage(content="Got it."),
                ]
            ),
            tools=[guarded_action, ask_user],
            checkpointer=checkpointer,
        )
        paused_ask = await agent_ask.ainvoke(
            {"messages": [{"role": "user", "content": "Start"}]},
            config=cfg_ask,
        )
        assert paused_ask["__interrupt__"][0].value["type"] == "waiting_input"
        res_ask = await agent_ask.ainvoke(Command(resume="main"), config=cfg_ask)
        assert any(
            isinstance(m, ToolMessage) and m.content == "clarified:main"
            for m in res_ask["messages"]
        )


def test_sec01_sec10_restricted_paths_and_url_redaction() -> None:
    """SEC-01/SEC-10: Hard-deny restricted mutation paths and redact URL query secrets."""
    policy = PermissionPolicy(PermissionsConfig(edit_policy="allow", command_policy="ask"))
    for bad_path in (".env", ".ENV", ".git/config", ".git/hooks/pre-commit", "keys/id_rsa"):
        ev = policy.evaluate(
            mode="build",
            tool_name="write_file",
            arguments={"relative_path": bad_path, "content": "x"},
        )
        assert ev.decision == "deny", f"Expected hard deny for {bad_path}, got {ev.decision}"

    sanitized = sanitize_arguments(
        {
            "url": "https://example.com/api?token=sgp_SECRET123&api_key=abc&page=2",
            "nested": ["https://example.com/?access_token=topsecret&ok=1"],
        }
    )
    assert "sgp_SECRET123" not in str(sanitized["url"])
    assert "abc" not in str(sanitized["url"])
    assert "page=2" in str(sanitized["url"])
    assert "topsecret" not in str(sanitized["nested"][0])
    assert "ok=1" in str(sanitized["nested"][0])


def test_sec06_secret_redaction_precision_and_pem_blocks() -> None:
    """F6/F11/F12: Redact full PEM blocks, suffixed/quoted keys; keep ordinary words."""
    from coding_agent.workspace.permissions import contains_secret, redact_secrets

    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAbody\n-----END RSA PRIVATE KEY-----"
    assert contains_secret(pem)
    assert "MIIEpAIBAAKCAQEAbody" not in redact_secrets(pem)
    assert "END RSA PRIVATE KEY" not in redact_secrets(pem)

    trunc_pem = "-----BEGIN PRIVATE KEY-----\nTRUNCATEDBODY12345"
    assert "TRUNCATEDBODY12345" not in redact_secrets(trunc_pem)

    assert "mySecretValue99" not in redact_secrets('{"password": "mySecretValue99"}')
    assert "wJalrXUtnFEMI" not in redact_secrets("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI")

    assert not contains_secret("task-management-service")
    assert redact_secrets("task-management-service") == "task-management-service"
    assert not contains_secret("bearer authentication is required")
    assert (
        redact_secrets("bearer authentication is required") == "bearer authentication is required"
    )

    assert "secretKeyBase99" not in redact_secrets("SECRET_KEY_BASE=secretKeyBase99")
    assert not contains_secret("tokenizer = AutoTokenizer.from_pretrained(name)")
    assert not contains_secret("max_tokens = config.max_tokens")


@pytest.mark.asyncio
async def test_bug03_receipt_state_machine_rejects_invalid_transitions(tmp_path: Path) -> None:
    """BUG-03: Block uncertain/denied/terminal state regressions in ReceiptService."""
    db_path = tmp_path / "app.sqlite3"
    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        receipts = ReceiptService(db)
        ws = await sessions.get_or_create_workspace(tmp_path)
        sess = await sessions.create_session(workspace_id=ws.id, title="t", model="m", mode="build")
        run, _claim = await sessions.start_run(
            session_id=sess.id,
            workspace_id=ws.id,
            model="m",
            mode="build",
            config_hash=compute_config_hash({"m": 1}),
        )
        op_u = await receipts.record_proposal(
            run_id=run.id, tool_call_id="u1", tool_name="run_command", arguments={"a": 1}
        )
        await receipts.transition_tool(tool_execution_id=op_u.id, new_status="uncertain")
        with pytest.raises(ReceiptConflictError):
            await receipts.transition_tool(tool_execution_id=op_u.id, new_status="waiting_approval")

        op_d = await receipts.record_proposal(
            run_id=run.id, tool_call_id="d1", tool_name="write_file", arguments={"a": 2}
        )
        await receipts.transition_tool(tool_execution_id=op_d.id, new_status="denied")
        with pytest.raises(ReceiptConflictError):
            await receipts.transition_tool(tool_execution_id=op_d.id, new_status="succeeded")
