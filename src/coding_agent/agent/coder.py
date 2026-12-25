"""Single LangChain ``create_agent`` coder agent and turn orchestration.

Connects the primary agent graph to:
- ``AgentRuntimeContext`` (trusted workspace/session/run metadata, no secrets)
- ``AsyncSqliteSaver`` checkpoints (``thread_id == session_id``)
- ``SessionService`` reservations and execution claims
- ``MessageService`` finalized user-visible history (preserving literal slash
  command input while sending resolved prompts to the graph)
- Custom LangChain ``@tool`` wrappers organized under ``workspace/tools/``:
  - Always (read-only): ``get_diagnostics``, ``find_definition``,
    ``find_references`` (LSP) and ``web_fetch``, ``sourcegraph`` (external)
  - Build mode only: ``write_file``, ``edit_file``, ``apply_patch``
    (filesystem) and ``run_command`` (commands)
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from deepagents.middleware.subagents import SubAgent
from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command, interrupt

from coding_agent.agent.middleware import build_core_middleware
from coding_agent.agent.prompts import build_system_prompt
from coding_agent.config.schema import (
    DEFAULT_DENY_GLOBS,
    AgentLimitsConfig,
    AgentMode,
    PermissionsConfig,
)
from coding_agent.storage import (
    ExecutionClaim,
    MessageService,
    RunRecord,
    SessionService,
    compute_config_hash,
)
from coding_agent.storage.file_history import FileHistoryService
from coding_agent.storage.receipts import ReceiptService
from coding_agent.workspace.lsp.client import LanguageServerSpec, LspClientManager
from coding_agent.workspace.tools import (
    build_command_tools,
    build_external_tools,
    build_filesystem_tools,
    build_lsp_tools,
    build_workspace_backend,
)
from coding_agent.workspace.tools.external import DEFAULT_SOURCEGRAPH_URL


@dataclass(frozen=True)
class AgentRuntimeContext:
    """Trusted non-secret execution context passed via LangGraph ``context_schema``.

    Never contains API keys, open DB connections, or subprocess handles.
    """

    workspace_id: str
    workspace_root: Path
    session_id: str
    run_id: str
    config_hash: str
    owner_token: str
    mode: AgentMode


@dataclass(frozen=True)
class TurnResult:
    """Observed outcome of one completed, waiting, or failed agent turn."""

    run: RunRecord
    assistant_text: str
    tool_events: list[tuple[str, str]]
    error: str | None = None
    last_diff: str = ""
    verification_status: str = "not_run"


@tool
def ask_user(question: str) -> str:
    """Ask the developer a clarifying question via LangGraph interrupt.

    Returns the developer's plain-text answer as untrusted data. Never grants
    tool or mutation approval.
    """
    answer = interrupt({"type": "waiting_input", "question": question})
    return str(answer)


def build_default_readonly_subagents(
    model: BaseChatModel,
    *,
    workspace_info_tool: BaseTool | None = None,
) -> tuple[SubAgent, ...]:
    """Return one bounded, isolated read-only subagent for ``task`` delegation."""
    return (
        {
            "name": "researcher",
            "model": model,
            "tools": [workspace_info_tool or get_workspace_info],
            "description": (
                "Read-only codebase investigator for focused searches and summaries. "
                "Cannot edit files, run commands, or delegate further."
            ),
            "system_prompt": (
                "You are a bounded read-only codebase investigator. "
                "Inspect workspace files only and return concise verified findings. "
                "Never attempt edits, shell commands, or recursive delegation."
            ),
            "mode": "isolated",
        },
    )


def _format_workspace_info(
    ctx: AgentRuntimeContext,
    permissions: PermissionsConfig | None,
) -> str:
    """Format workspace metadata using the effective runtime permission policy."""
    env_line = ""
    if ctx.mode == "build":
        from coding_agent.workspace.tools.commands import detect_execution_environment

        effective_perms = permissions if permissions is not None else PermissionsConfig()
        info = detect_execution_environment(ctx.workspace_root, effective_perms)
        tools = ", ".join(info.available_executables) or "none"
        env_line = (
            f"\nexec_backend={info.backend}\n"
            f"available_executables={tools}\n"
            f"gui_status={info.gui_status}"
        )
    return (
        f"workspace={ctx.workspace_root}\n"
        f"workspace_id={ctx.workspace_id}\n"
        f"mode={ctx.mode}\n"
        f"exists={ctx.workspace_root.exists()}"
        f"{env_line}"
    )


def _build_workspace_info_tool(permissions: PermissionsConfig | None) -> BaseTool:
    """Create ``get_workspace_info`` bound to runtime ``permissions``."""

    @tool("get_workspace_info")
    def _get_workspace_info(runtime: ToolRuntime[AgentRuntimeContext]) -> str:
        """Return basic read-only metadata and effective execution environment info."""
        return _format_workspace_info(runtime.context, permissions)

    return _get_workspace_info


@tool
def get_workspace_info(runtime: ToolRuntime[AgentRuntimeContext]) -> str:
    """Return basic read-only metadata about the active trusted workspace."""
    return _format_workspace_info(runtime.context, None)


def build_coder_agent(
    *,
    model: BaseChatModel,
    mode: AgentMode,
    workspace_root: Path,
    limits: AgentLimitsConfig,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    extra_tools: Sequence[BaseTool] = (),
    skill_sources: Sequence[str] = (),
    extra_routes: dict[str, Any] | None = None,
    subagents: Sequence[SubAgent] = (),
    permissions: PermissionsConfig | None = None,
    receipts: ReceiptService | None = None,
    history: FileHistoryService | None = None,
    memory_lines: Sequence[str] = (),
    ignored_dirs: tuple[str, ...] = (".git", ".venv", "__pycache__", "node_modules"),
    max_read_bytes: int = 200_000,
    language_servers: dict[str, LanguageServerSpec] | None = None,
    lsp_client_manager: LspClientManager | None = None,
    sourcegraph_url: str = DEFAULT_SOURCEGRAPH_URL,
    sourcegraph_token: str | None = None,
    tavily_api_key: str | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
    enable_subagents: bool = False,
    model_thread_limit: int | None = None,
    tool_thread_limit: int | None = None,
) -> Any:
    """Create the single primary LangChain ``create_agent`` graph.

    Read-only LSP and external wrappers are registered in all modes.
    Build-mode mutating/command tools (``write_file``, ``edit_file``,
    ``apply_patch``, ``run_command``) are attached ONLY when ``mode == 'build'``
    and ``permissions``/``receipts``/``history`` services are supplied.
    """
    workspace_info_tool = _build_workspace_info_tool(permissions)
    tools: list[BaseTool] = [
        workspace_info_tool,
        ask_user,
        *build_lsp_tools(
            language_servers=language_servers,
            permissions=permissions,
            receipts=receipts,
            ignored_dirs=ignored_dirs,
            client_manager=lsp_client_manager,
        ),
        *build_external_tools(
            permissions=permissions,
            receipts=receipts,
            sourcegraph_url=sourcegraph_url,
            sourcegraph_token=sourcegraph_token,
            tavily_api_key=tavily_api_key,
            transport=http_transport,
        ),
        *extra_tools,
    ]
    if mode == "build" and permissions is not None and receipts is not None and history is not None:
        tools.extend(
            build_filesystem_tools(
                permissions=permissions,
                receipts=receipts,
                history=history,
                ignored_dirs=ignored_dirs,
            )
        )
        tools.extend(
            build_command_tools(
                permissions=permissions,
                receipts=receipts,
                ignored_dirs=ignored_dirs,
            )
        )

    effective_deny_globs = permissions.deny_globs if permissions is not None else DEFAULT_DENY_GLOBS
    fs_backend = build_workspace_backend(
        workspace_root=workspace_root,
        deny_globs=effective_deny_globs,
        ignored_dirs=ignored_dirs,
        read_only=True,
        max_read_bytes=max_read_bytes,
        extra_routes=extra_routes,
    )
    effective_subagents = (
        tuple(subagents)
        if subagents
        else (
            build_default_readonly_subagents(model, workspace_info_tool=workspace_info_tool)
            if enable_subagents
            else ()
        )
    )
    middleware = build_core_middleware(
        limits,
        mode=mode,
        model=model,
        filesystem_backend=fs_backend,
        skill_sources=skill_sources,
        subagents=effective_subagents,
        model_thread_limit=model_thread_limit,
        tool_thread_limit=tool_thread_limit,
    )
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=build_system_prompt(
            mode=mode,
            workspace_root=workspace_root,
            memories=memory_lines,
            deny_globs=effective_deny_globs,
            ignored_dirs=ignored_dirs,
        ),
        middleware=middleware,
        context_schema=AgentRuntimeContext,
        checkpointer=checkpointer,
    )


def _classify_verification_status(tool_events: Sequence[tuple[str, str]]) -> str:
    """Derive deterministic verification status from observed tool outputs.

    Returns ``"passed"``, ``"failed"``, ``"blocked"``, or ``"not_run"`` so an
    LLM summary cannot mask failed, denied, or environment-blocked checks.
    """
    mutated = False
    last_cmd_status: str | None = None
    saw_blocked = False
    for name, output in tool_events:
        if name in {"write_file", "edit_file", "apply_patch"} and not output.startswith(
            ("ERROR:", "DENIED:", "REJECTED")
        ):
            mutated = True
            last_cmd_status = None
        elif name == "run_command":
            if output.startswith(("DENIED:", "UNAVAILABLE:")) or (
                "[env:" in output
                or "libtk" in output.lower()
                or "no module named '_tkinter'" in output.lower()
            ):
                saw_blocked = True
                last_cmd_status = "blocked"
            elif (
                output.startswith("ERROR:")
                or "status=failed" in output
                or "status=uncertain" in output
            ):
                last_cmd_status = "failed"
            elif "status=succeeded" in output:
                last_cmd_status = "passed"
    if last_cmd_status is not None:
        return last_cmd_status
    if saw_blocked:
        return "blocked"
    if mutated:
        return "not_run"
    return "not_run"


def _extract_assistant_text(message: AIMessage) -> str:
    """Convert AIMessage content (str or content-block list) to plain text."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "".join(parts)


async def run_agent_turn(
    *,
    agent: Any,
    sessions: SessionService,
    messages: MessageService,
    workspace_id: str,
    workspace_root: Path,
    session_id: str,
    model_id: str,
    mode: AgentMode,
    display_user_text: str,
    prompt_user_text: str | None = None,
    on_tool_event: Callable[[str, str], None] | None = None,
    on_text_chunk: Callable[[str], None] | None = None,
    on_interrupt: Callable[[dict[str, Any]], str] | None = None,
    on_todos: Callable[[list[dict[str, Any]]], None] | None = None,
    config_summary: dict[str, Any] | None = None,
) -> TurnResult:
    """Execute one streaming agent turn with optional interactive interrupt handling."""
    effective_prompt = prompt_user_text if prompt_user_text is not None else display_user_text
    effective_summary: dict[str, Any] = (
        {"model": model_id, "mode": mode, **config_summary}
        if config_summary is not None
        else {"model": model_id, "mode": mode}
    )
    cfg_hash = compute_config_hash(effective_summary)

    run, claim = await sessions.start_run(
        session_id=session_id,
        workspace_id=workspace_id,
        model=model_id,
        mode=mode,
        config_hash=cfg_hash,
    )
    await messages.append_message(
        session_id=session_id,
        run_id=run.id,
        role="user",
        content=display_user_text,
        message_id=f"{run.id}:user",
    )

    runtime_context = AgentRuntimeContext(
        workspace_id=workspace_id,
        workspace_root=workspace_root,
        session_id=session_id,
        run_id=run.id,
        config_hash=cfg_hash,
        owner_token=claim.owner_token,
        mode=mode,
    )
    graph_config: RunnableConfig = {"configurable": {"thread_id": session_id}}

    assistant_chunks: list[str] = []
    tool_events: list[tuple[str, str]] = []
    pending_input: Any = {"messages": [{"role": "user", "content": effective_prompt}]}

    try:
        waiting_status = await _stream_agent_loop(
            agent=agent,
            pending_input=pending_input,
            graph_config=graph_config,
            runtime_context=runtime_context,
            tool_events=tool_events,
            assistant_chunks=assistant_chunks,
            on_tool_event=on_tool_event,
            on_text_chunk=on_text_chunk,
            on_interrupt=on_interrupt,
            on_todos=on_todos,
        )
        if waiting_status is not None:
            waiting_run = await sessions.transition_run(
                claim=claim,
                new_status=waiting_status,  # type: ignore[arg-type]
                release_claim=True,
            )
            return TurnResult(
                run=waiting_run,
                assistant_text=assistant_chunks[-1] if assistant_chunks else "",
                tool_events=tool_events,
            )
    except asyncio.CancelledError:
        await _finalize_run_safely(
            sessions=sessions,
            claim=claim,
            status="cancelled",
            error="Run cancelled.",
        )
        raise
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        failed_run = await _finalize_run_safely(
            sessions=sessions,
            claim=claim,
            status="failed",
            error=err_text,
        )
        return TurnResult(
            run=failed_run,
            assistant_text=assistant_chunks[-1] if assistant_chunks else "",
            tool_events=tool_events,
            error=err_text,
        )
    assistant_text = assistant_chunks[-1] if assistant_chunks else ""

    if assistant_text:
        await messages.append_message(
            session_id=session_id,
            run_id=run.id,
            role="assistant",
            content=assistant_text,
            message_id=f"{run.id}:assistant",
        )

    completed_run = await _finalize_run_safely(
        sessions=sessions,
        claim=claim,
        status="succeeded",
        error=None,
    )
    return TurnResult(
        run=completed_run,
        assistant_text=assistant_text,
        tool_events=tool_events,
        verification_status=_classify_verification_status(tool_events),
    )


async def resume_agent_turn(
    *,
    agent: Any,
    sessions: SessionService,
    messages: MessageService,
    run_id: str,
    expected_config_hash: str,
    workspace_id: str,
    workspace_root: Path,
    session_id: str,
    mode: AgentMode,
    on_tool_event: Callable[[str, str], None] | None = None,
    on_text_chunk: Callable[[str], None] | None = None,
    on_interrupt: Callable[[dict[str, Any]], str],
    on_todos: Callable[[list[dict[str, Any]]], None] | None = None,
    limits: AgentLimitsConfig | None = None,
    receipts: ReceiptService | None = None,
) -> TurnResult:
    """Claim an unowned waiting run and resume its LangGraph checkpoint."""
    claim = await sessions.claim_run(
        run_id=run_id,
        expected_config_hash=expected_config_hash,
    )
    runtime_context = AgentRuntimeContext(
        workspace_id=workspace_id,
        workspace_root=workspace_root,
        session_id=session_id,
        run_id=run_id,
        config_hash=expected_config_hash,
        owner_token=claim.owner_token,
        mode=mode,
    )
    graph_config: RunnableConfig = {"configurable": {"thread_id": session_id}}
    assistant_chunks: list[str] = []
    tool_events: list[tuple[str, str]] = []

    try:
        state = await agent.aget_state(graph_config)
        pending_interrupts: list[tuple[str | None, dict[str, Any]]] = []
        for task in getattr(state, "tasks", ()) or ():
            for item in getattr(task, "interrupts", ()) or ():
                val = getattr(item, "value", item)
                int_id = getattr(item, "id", None)
                payload = (
                    val if isinstance(val, dict) else {"type": "waiting_approval", "value": val}
                )
                pending_interrupts.append((int_id, payload))

        if not pending_interrupts:
            await sessions.transition_run(
                claim=claim,
                new_status="failed",
                error="No pending interrupts found.",
                release_claim=True,
            )
            failed_run = await sessions.get_run(run_id)
            assert failed_run is not None
            return TurnResult(
                run=failed_run,
                assistant_text="",
                tool_events=[],
                error="No pending interrupts found.",
            )

        if limits is not None and receipts is not None:
            cur = await receipts.db.connection.execute(
                "SELECT COUNT(*) FROM tool_executions WHERE run_id = ? "
                "AND status NOT IN ('waiting_approval', 'waiting_input')",
                (run_id,),
            )
            row = await cur.fetchone()
            used_tools = int(row[0]) if row is not None else 0
            if used_tools >= limits.max_tool_calls:
                msg = (
                    f"Run '{run_id}' exceeded persisted tool call limit "
                    f"({used_tools}/{limits.max_tool_calls}); refusing resume."
                )
                await sessions.transition_run(
                    claim=claim, new_status="failed", error=msg, release_claim=True
                )
                failed_run = await sessions.get_run(run_id)
                assert failed_run is not None
                return TurnResult(run=failed_run, assistant_text="", tool_events=[], error=msg)
        await sessions.transition_run(claim=claim, new_status="running")
        pending_input = _build_resume_command(pending_interrupts, on_interrupt)
        await _stream_agent_loop(
            agent=agent,
            pending_input=pending_input,
            graph_config=graph_config,
            runtime_context=runtime_context,
            tool_events=tool_events,
            assistant_chunks=assistant_chunks,
            on_tool_event=on_tool_event,
            on_text_chunk=on_text_chunk,
            on_interrupt=on_interrupt,
            on_todos=on_todos,
        )
        assistant_text = assistant_chunks[-1] if assistant_chunks else ""
        if assistant_text:
            await messages.append_message(
                session_id=session_id,
                run_id=run_id,
                role="assistant",
                content=assistant_text,
                message_id=f"{run_id}:assistant",
            )
    except asyncio.CancelledError:
        await _finalize_run_safely(
            sessions=sessions, claim=claim, status="cancelled", error="Resumed run cancelled."
        )
        raise
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        failed_run = await _finalize_run_safely(
            sessions=sessions, claim=claim, status="failed", error=err_text
        )
        return TurnResult(
            run=failed_run,
            assistant_text=assistant_chunks[-1] if assistant_chunks else "",
            tool_events=tool_events,
            error=err_text,
        )

    completed = await _finalize_run_safely(
        sessions=sessions, claim=claim, status="succeeded", error=None
    )
    return TurnResult(
        run=completed,
        assistant_text=assistant_chunks[-1] if assistant_chunks else "",
        tool_events=tool_events,
        verification_status=_classify_verification_status(tool_events),
    )


async def _finalize_run_safely(
    *,
    sessions: SessionService,
    claim: ExecutionClaim,
    status: str,
    error: str | None,
) -> RunRecord:
    """Finalize run status and release the execution claim."""
    assert status in {"succeeded", "failed", "cancelled"}
    return await sessions.transition_run(
        claim=claim,
        new_status=status,  # type: ignore[arg-type]
        error=error,
        release_claim=True,
    )


def _build_resume_command(
    interrupt_items: list[tuple[str | None, dict[str, Any]]],
    on_interrupt: Callable[[dict[str, Any]], str],
) -> Command[Any]:
    """Construct a LangGraph ``Command(resume=...)`` for one or more interrupts."""
    if len(interrupt_items) == 1 and interrupt_items[0][0] is None:
        return Command(resume=on_interrupt(interrupt_items[0][1]))
    resume_map: dict[str, str] = {}
    for int_id, payload in interrupt_items:
        decision = on_interrupt(payload)
        if int_id is not None:
            resume_map[int_id] = decision
    return Command(resume=resume_map)


async def _stream_agent_loop(
    *,
    agent: Any,
    pending_input: Any,
    graph_config: RunnableConfig,
    runtime_context: AgentRuntimeContext,
    tool_events: list[tuple[str, str]],
    assistant_chunks: list[str],
    on_tool_event: Callable[[str, str], None] | None,
    on_text_chunk: Callable[[str], None] | None,
    on_interrupt: Callable[[dict[str, Any]], str] | None,
    on_todos: Callable[[list[dict[str, Any]]], None] | None,
) -> str | None:
    """Stream graph updates across interrupts; return ``waiting_status`` if paused."""
    while True:
        interrupt_items: list[tuple[str | None, dict[str, Any]]] = []
        async for chunk in agent.astream(
            pending_input,
            config=graph_config,
            context=runtime_context,
            stream_mode="updates",
        ):
            if "__interrupt__" in chunk:
                raw_int = chunk["__interrupt__"]
                if isinstance(raw_int, (list, tuple)):
                    for item in raw_int:
                        val = getattr(item, "value", item)
                        int_id = getattr(item, "id", None)
                        payload = (
                            val
                            if isinstance(val, dict)
                            else {"type": "waiting_approval", "value": val}
                        )
                        interrupt_items.append((int_id, payload))
                continue
            for node_output in chunk.values():
                if not isinstance(node_output, dict):
                    continue
                raw_todos = node_output.get("todos")
                if isinstance(raw_todos, list) and on_todos is not None:
                    on_todos([dict(item) for item in raw_todos if isinstance(item, dict)])
                for msg in node_output.get("messages", []):
                    if isinstance(msg, ToolMessage):
                        event = (msg.name or "tool", str(msg.content))
                        tool_events.append(event)
                        if on_tool_event is not None:
                            on_tool_event(event[0], event[1])
                    elif isinstance(msg, AIMessage):
                        text = _extract_assistant_text(msg)
                        if text:
                            assistant_chunks.append(text)
                            if on_text_chunk is not None:
                                on_text_chunk(text)
        if not interrupt_items:
            return None
        if on_interrupt is None:
            all_input = all(
                payload.get("type") == "waiting_input" for _, payload in interrupt_items
            )
            return "waiting_input" if all_input else "waiting_approval"
        pending_input = _build_resume_command(interrupt_items, on_interrupt)
