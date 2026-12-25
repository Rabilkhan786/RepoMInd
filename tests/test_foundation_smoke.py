"""Phase 1 foundation and architecture validation smoke tests.

Verifies that Python 3.12, the locked dependency set, direct LangChain
``create_agent`` middleware composition, guarded backend routing,
metadata-first skill discovery, bounded read-only subagent specs,
tool calling/streaming, and persistent ``AsyncSqliteSaver``
interrupt/resume all work together on synthetic fixtures.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.middleware import (
    FilesystemMiddleware,
    SkillsMiddleware,
    SubAgentMiddleware,
    UnsupportedContentMiddleware,
)
from deepagents.middleware.subagents import SubAgent
from langchain.agents import create_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command, interrupt
from langmem import create_memory_manager

import coding_agent


class ScriptedToolChatModel(BaseChatModel):
    """Minimal offline chat model that replays scripted AI responses."""

    responses: list[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        """Return a stable identifier for this test double."""
        return "scripted-tool-chat-model"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ScriptedToolChatModel:
        """Accept tool bindings without modifying scripted responses."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Return the next scripted AI message."""
        index = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream the next scripted message as a single deterministic chunk."""
        message = (
            self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            .generations[0]
            .message
        )
        assert isinstance(message, AIMessage)
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=message.content,
                tool_calls=message.tool_calls,
                id=message.id,
            )
        )


def test_python_and_package_baseline(tmp_path: Path) -> None:
    """Confirm Python 3.12, package metadata, and Windows path resolution."""
    assert sys.version_info[:2] == (3, 12)
    assert coding_agent.__version__ == "0.1.0"
    workspace = tmp_path / "sample_workspace"
    workspace.mkdir()
    assert workspace.resolve().is_absolute()
    assert workspace.resolve().exists()


def test_langmem_imports_and_builds_runnable() -> None:
    """Confirm langmem imports cleanly (including orjson) and exposes memory manager API."""
    model = ScriptedToolChatModel(responses=[AIMessage(content="ok")])
    manager = create_memory_manager(model)
    assert callable(getattr(manager, "ainvoke", None))


def test_create_agent_composition_and_effective_tools(tmp_path: Path) -> None:
    """Verify single create_agent root composes Deep Agents middleware safely."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "hello.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")

    skills_root = tmp_path / "skills"
    review_dir = skills_root / "code-review"
    review_dir.mkdir(parents=True)
    (review_dir / "SKILL.md").write_text(
        "---\n"
        "name: code-review\n"
        "description: Review Python diffs for correctness.\n"
        "---\n"
        "FULL_SKILL_BODY_SENTINEL: check edge cases carefully.\n",
        encoding="utf-8",
    )

    ws_backend = FilesystemBackend(root_dir=workspace, virtual_mode=True)
    skills_backend = FilesystemBackend(root_dir=skills_root, virtual_mode=True)
    backend = CompositeBackend(
        default=ws_backend,
        routes={"/skills/": skills_backend, "/artifacts/": StateBackend()},
        artifacts_root="/artifacts/",
    )

    @tool
    def echo_info(text: str) -> str:
        """Return synthetic read-only info for smoke testing."""
        return f"info:{text}"

    subagent_spec: SubAgent = {
        "name": "code-inspector",
        "description": "Read-only code investigation helper.",
        "system_prompt": "Inspect code using only the provided read-only tools.",
        "tools": [echo_info],
        "model": ScriptedToolChatModel(responses=[AIMessage(content="done")]),
    }

    model = ScriptedToolChatModel(responses=[AIMessage(content="ready")])
    agent = create_agent(
        model=model,
        tools=[],
        middleware=[
            FilesystemMiddleware(
                backend=backend,
                tools=["ls", "glob", "grep", "read_file"],
            ),
            SkillsMiddleware(
                backend=backend,
                sources=["/skills/"],
            ),
            SubAgentMiddleware(
                backend=backend,
                subagents=[subagent_spec],
            ),
            UnsupportedContentMiddleware(),
        ],
    )

    # Confirm the compiled graph exposes only read-only filesystem tools plus task.
    tool_node = agent.nodes.get("tools")
    assert tool_node is not None
    tools_by_name: dict[str, BaseTool] = tool_node.bound.tools_by_name
    assert {"ls", "glob", "grep", "read_file", "task"}.issubset(tools_by_name.keys())
    forbidden = {"write_file", "edit_file", "delete", "execute"}
    assert forbidden.isdisjoint(tools_by_name.keys())

    # Confirm CompositeBackend routes /artifacts/ to StateBackend, not the real workspace.
    routed_backend, routed_key = backend._get_backend_and_key("/artifacts/note.txt")
    assert isinstance(routed_backend, StateBackend)
    assert routed_key == "/note.txt"
    assert not (workspace / "artifacts").exists()
    assert not (workspace / "note.txt").exists()

    # Confirm /skills/ routes to the read-only skills backend and loads metadata only.
    skills_target, skills_key = backend._get_backend_and_key("/skills/code-review/SKILL.md")
    assert skills_target is skills_backend
    assert skills_key == "/code-review/SKILL.md"

    result = agent.invoke({"messages": [{"role": "user", "content": "Hello"}]})
    assert result["messages"][-1].content == "ready"
    # Full skill body must not be eagerly injected into the conversation messages.
    assert all("FULL_SKILL_BODY_SENTINEL" not in str(m.content) for m in result["messages"])


@pytest.mark.asyncio
async def test_tool_calling_and_streaming() -> None:
    """Verify native tool dispatch and async streaming on create_agent."""

    @tool
    def safe_lookup(symbol: str) -> str:
        """Return a fixed synthetic lookup result."""
        return f"found:{symbol}"

    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "safe_lookup", "args": {"symbol": "auth"}, "id": "call-1"}],
            ),
            AIMessage(content="Located auth symbol."),
        ]
    )

    agent = create_agent(model=model, tools=[safe_lookup])

    chunks: list[dict[str, Any]] = []
    stream: AsyncIterator[dict[str, Any]] = agent.astream(
        {"messages": [{"role": "user", "content": "Where is auth?"}]},
        stream_mode="updates",
    )
    async for chunk in stream:
        chunks.append(chunk)

    assert len(chunks) >= 2
    tool_messages = [
        msg
        for chunk in chunks
        for node_output in chunk.values()
        if isinstance(node_output, dict)
        for msg in node_output.get("messages", [])
        if isinstance(msg, ToolMessage)
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "found:auth"


@pytest.mark.asyncio
async def test_persistent_checkpoint_interrupt_and_resume(tmp_path: Path) -> None:
    """Verify AsyncSqliteSaver persists an interrupt and resumes after reopening."""
    db_path = tmp_path / "checkpoints.sqlite3"
    thread_config: RunnableConfig = {"configurable": {"thread_id": "session-smoke-1"}}

    @tool
    def needs_approval(target: str) -> str:
        """Pause for human approval before returning a synthetic result."""
        decision = interrupt({"action": "needs_approval", "target": target})
        return f"resumed:{target}:{decision}"

    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "needs_approval", "args": {"target": "demo.py"}, "id": "call-int-1"}
                ],
            ),
            AIMessage(content="Approval handled."),
        ]
    )

    # First session: run until the interrupt pauses execution.
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        agent = create_agent(model=model, tools=[needs_approval], checkpointer=checkpointer)
        paused = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Run demo"}]},
            config=thread_config,
        )
        assert "__interrupt__" in paused
        assert len(paused["__interrupt__"]) == 1
        assert paused["__interrupt__"][0].value == {
            "action": "needs_approval",
            "target": "demo.py",
        }

    # Second session: simulate restart by reopening the same SQLite checkpoint file.
    resume_model = ScriptedToolChatModel(responses=[AIMessage(content="Approval handled.")])
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        agent = create_agent(
            model=resume_model,
            tools=[needs_approval],
            checkpointer=checkpointer,
        )
        resumed = await agent.ainvoke(Command(resume="approved"), config=thread_config)
        tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert any(m.content == "resumed:demo.py:approved" for m in tool_msgs)
        assert resumed["messages"][-1].content == "Approval handled."


def test_windows_asyncio_event_loop_runs() -> None:
    """Confirm asyncio.run executes cleanly on the current Windows Python runtime."""

    async def _ping() -> str:
        await asyncio.sleep(0)
        return "pong"

    assert asyncio.run(_ping()) == "pong"
