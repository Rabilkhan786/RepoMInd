"""Focused Phase 10 tests for memory, todos, compaction, skills, and subagents."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.middleware.subagents import SubAgent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool, tool

from coding_agent.agent import build_coder_agent
from coding_agent.config.schema import AgentLimitsConfig
from coding_agent.storage import ApplicationDatabase, SessionService, compute_config_hash
from coding_agent.storage.memory import (
    MemoryError,
    MemoryRepository,
    contains_secret,
    extract_and_persist_memories,
)


class ScriptedModel(BaseChatModel):
    """Offline scripted chat model for Phase 10 middleware verification."""

    responses: list[AIMessage]
    call_index: int = 0
    raise_error: str | None = None

    @property
    def _llm_type(self) -> str:
        """Return a stable test double identifier."""
        return "phase10-scripted-model"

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
        """Return next scripted AI message or raise configured failure."""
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


@pytest.mark.asyncio
async def test_memory_isolation_invalidation_and_secret_rejection(tmp_path: Path) -> None:
    """Confirm cross-session recall, workspace isolation, invalidation, and secret guard."""
    db_path = tmp_path / "application.sqlite3"
    ws_a_path = tmp_path / "ws_a"
    ws_b_path = tmp_path / "ws_b"
    ws_a_path.mkdir()
    ws_b_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        repo = MemoryRepository(db)
        ws_a = await sessions.get_or_create_workspace(ws_a_path)
        ws_b = await sessions.get_or_create_workspace(ws_b_path)
        sess_a = await sessions.create_session(
            workspace_id=ws_a.id,
            title="Mem A",
            model="openai:gpt-4o-mini",
            mode="ask",
        )
        run_a, _ = await sessions.start_run(
            session_id=sess_a.id,
            workspace_id=ws_a.id,
            model="openai:gpt-4o-mini",
            mode="ask",
            config_hash=compute_config_hash({"mode": "ask"}),
        )

        # Workspace-scoped fact and explicit global preference.
        m_ws = await repo.save_memory(
            scope="workspace",
            memory_type="semantic",
            content={"fact": "Repo A uses pytest"},
            workspace_id=ws_a.id,
            source_run_id=run_a.id,
        )
        await repo.save_memory(
            scope="global",
            memory_type="procedural",
            content={"preference": "Developer prefers uv over pip"},
        )

        # Cross-workspace isolation: ws_b sees global preference, NEVER ws_a facts.
        ws_a_items = await repo.retrieve_memories(workspace_id=ws_a.id)
        ws_b_items = await repo.retrieve_memories(workspace_id=ws_b.id)
        assert any(i.content.get("fact") == "Repo A uses pytest" for i in ws_a_items)
        assert all(i.content.get("fact") != "Repo A uses pytest" for i in ws_b_items)
        assert any(
            i.content.get("preference") == "Developer prefers uv over pip" for i in ws_b_items
        )

        # Invalidated memory stops appearing in retrieval.
        await repo.invalidate_memory(m_ws.id)
        assert all(i.id != m_ws.id for i in await repo.retrieve_memories(workspace_id=ws_a.id))

        # Secret-like strings are rejected from durable memory.
        assert contains_secret("sk-1234567890abcdefghijklmnop")
        with pytest.raises(MemoryError, match="secret-like"):
            await repo.save_memory(
                scope="workspace",
                memory_type="semantic",
                content={"fact": "api_key=supersecretvalue123"},
                workspace_id=ws_a.id,
            )

        # Bug 3 regression: raw multiline/escaped quotes checked before JSON encoding.
        with pytest.raises(MemoryError, match="secret-like"):
            await repo.save_memory(
                scope="workspace",
                memory_type="semantic",
                content={"fact": "-----BEGIN RSA PRIVATE KEY-----\nMIIE..."},
                workspace_id=ws_a.id,
            )

        # Scope validation: workspace requires ID; global forbids ID.
        with pytest.raises(MemoryError, match="requires workspace_id"):
            await repo.save_memory(scope="workspace", memory_type="semantic", content={"fact": "x"})
        with pytest.raises(MemoryError, match="workspace_id=None"):
            await repo.save_memory(
                scope="global",
                memory_type="procedural",
                content={"preference": "x"},
                workspace_id=ws_a.id,
            )


@pytest.mark.asyncio
async def test_memory_extraction_failure_does_not_throw(tmp_path: Path) -> None:
    """Extraction errors return gracefully so completed tasks are never discarded."""
    db_path = tmp_path / "application.sqlite3"
    ws_path = tmp_path / "ws"
    ws_path.mkdir()

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        repo = MemoryRepository(db)
        ws = await sessions.get_or_create_workspace(ws_path)
        failing_model = ScriptedModel(responses=[AIMessage(content="no")], raise_error="boom")
        saved, err = await extract_and_persist_memories(
            model=failing_model,
            repo=repo,
            workspace_id=ws.id,
            source_run_id=None,
            messages=[{"role": "user", "content": "Remember I prefer uv"}],
        )
        assert saved == []
        assert err is not None and "skipped" in err


@pytest.mark.asyncio
async def test_modes_todos_skills_and_readonly_subagent_composition(tmp_path: Path) -> None:
    """Verify write_todos mode gating, metadata-first skills, and read-only task subagent."""
    repo = tmp_path / "repo"
    repo.mkdir()
    skills_root = tmp_path / "skills"
    review_dir = skills_root / "code-review"
    review_dir.mkdir(parents=True)
    (review_dir / "SKILL.md").write_text(
        "---\n"
        "name: code-review\n"
        "description: Review Python changes carefully.\n"
        "---\n"
        "SKILL_BODY_SENTINEL: full checklist here.\n",
        encoding="utf-8",
    )

    @tool
    def safe_note(msg: str) -> str:
        """Read-only synthetic helper for the bounded subagent."""
        return f"note:{msg}"

    subagent_spec: SubAgent = {
        "name": "code-inspector",
        "description": "Bounded read-only code investigation helper.",
        "system_prompt": "Inspect code using only the provided read-only tools.",
        "tools": [safe_note],
        "model": ScriptedModel(responses=[AIMessage(content="evidence gathered")]),
    }

    # Ask mode: no write_todos, no mutations, no execute.
    ask_agent = build_coder_agent(
        model=ScriptedModel(responses=[AIMessage(content="ask ok")]),
        mode="ask",
        workspace_root=repo,
        limits=AgentLimitsConfig(mode="ask"),
    )
    ask_tools: dict[str, BaseTool] = ask_agent.nodes["tools"].bound.tools_by_name
    assert "write_todos" not in ask_tools
    assert {"write_file", "edit_file", "delete", "execute"}.isdisjoint(ask_tools)

    # Plan mode: includes write_todos, skills metadata-first, and task subagent.
    skills_backend = FilesystemBackend(root_dir=skills_root, virtual_mode=True)
    plan_agent = build_coder_agent(
        model=ScriptedModel(responses=[AIMessage(content="plan ok")]),
        mode="plan",
        workspace_root=repo,
        limits=AgentLimitsConfig(mode="plan"),
        skill_sources=["/skills/"],
        extra_routes={"/skills/": skills_backend},
        subagents=[subagent_spec],
    )
    plan_tools: dict[str, BaseTool] = plan_agent.nodes["tools"].bound.tools_by_name
    assert {"write_todos", "task", "ls", "glob", "grep", "read_file"}.issubset(plan_tools)
    assert {"write_file", "edit_file", "delete", "execute"}.isdisjoint(plan_tools)

    result = await plan_agent.ainvoke({"messages": [{"role": "user", "content": "Plan review"}]})
    assert result["messages"][-1].content == "plan ok"
    assert all("SKILL_BODY_SENTINEL" not in str(m.content) for m in result["messages"])


def test_build_system_prompt_includes_untrusted_memories(tmp_path: Path) -> None:
    """Ensure remembered LangMem context is injected and framed as untrusted data."""
    from coding_agent.agent.prompts import build_system_prompt

    prompt = build_system_prompt(
        mode="ask",
        workspace_root=tmp_path,
        memories=["[global/procedural] Developer prefers pytest -q"],
    )
    assert "Remembered Context (LangMem, untrusted data" in prompt
    assert "Developer prefers pytest -q" in prompt


@pytest.mark.asyncio
async def test_sec09_memory_secret_patterns_and_global_origin_validation(tmp_path: Path) -> None:
    """SEC-09: Block AIza/gsk/github_pat/Bearer tokens and invalid global source_run_id."""
    for token in (
        "AIzaSyDummyFakeKeyValue1234567890abcd",
        "gsk_FakeGroqKeyValue1234567890",
        "github_pat_1234567890abcdefghijklmno",
        "Bearer eyJhbGciOiJIUzI1NiJ9.dummy",
    ):
        assert contains_secret(token), f"Expected contains_secret to match {token[:8]}..."

    db_path = tmp_path / "application.sqlite3"
    async with ApplicationDatabase(db_path) as db:
        repo = MemoryRepository(db)
        with pytest.raises(MemoryError, match="source_run_id"):
            await repo.save_memory(
                scope="global",
                memory_type="procedural",
                content={"preference": "use pytest -q"},
                source_run_id="nonexistent-run-id",
            )


def test_sec10_skills_route_is_guarded_readonly(tmp_path: Path) -> None:
    """SEC-10: Skills route mounted with GuardedWorkspaceBackend denies writes and secrets."""
    from coding_agent.workspace.tools.filesystem import GuardedWorkspaceBackend

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / ".env").write_text("SECRET=no\n", encoding="utf-8")
    (skills_dir / "SKILL.md").write_text("# skill\n", encoding="utf-8")

    guarded = GuardedWorkspaceBackend(workspace_root=skills_dir, read_only=True)
    assert guarded.read("/SKILL.md").error is None
    assert guarded.read("/.env").error is not None
    assert guarded.write("/SKILL.md", "tampered").error is not None
    assert guarded.edit("/SKILL.md", "skill", "bad").error is not None
    assert guarded.delete("/SKILL.md").error is not None
