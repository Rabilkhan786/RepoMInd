"""Built-in LangChain and Deep Agents middleware composition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NotRequired

from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware import (
    FilesystemMiddleware,
    SkillsMiddleware,
    SubAgentMiddleware,
    UnsupportedContentMiddleware,
)
from deepagents.middleware.subagents import SubAgent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage

from coding_agent.config.schema import AgentLimitsConfig, AgentMode

READ_ONLY_FILESYSTEM_TOOLS: list[Any] = ["ls", "glob", "grep", "read_file"]


class _RunBudgetState(AgentState[Any]):
    """Checkpointed per-run call counters scoped by ``runtime.context.run_id``."""

    active_run_id: NotRequired[str]
    run_model_calls_used: NotRequired[int]
    run_tool_calls_used: NotRequired[int]


class PersistentRunBudgetMiddleware(AgentMiddleware[_RunBudgetState, Any]):
    """Persist per-run model and tool call budgets in LangGraph checkpointed state.

    Unlike LangChain's ``UntrackedValue`` ``run_limit`` counters, these fields
    survive approval interrupts, clarification pauses, and process restarts.
    Counters reset automatically whenever ``runtime.context.run_id`` changes so
    every independent new run receives a fresh budget.
    """

    state_schema = _RunBudgetState

    def __init__(self, *, max_model_calls: int, max_tool_calls: int) -> None:
        """Store trusted per-run model and tool call ceilings."""
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls

    def _run_id(self, runtime: Any) -> str:
        ctx = getattr(runtime, "context", None)
        return str(getattr(ctx, "run_id", "") or "")

    def before_model(self, state: _RunBudgetState, runtime: Any) -> dict[str, Any] | None:
        """Enforce persisted per-run limits before each model call (reset on new run_id)."""
        run_id = self._run_id(runtime)
        if not run_id:
            return None
        if state.get("active_run_id") != run_id:
            return {
                "active_run_id": run_id,
                "run_model_calls_used": 0,
                "run_tool_calls_used": 0,
            }
        used_models = int(state.get("run_model_calls_used", 0))
        if used_models >= self.max_model_calls:
            raise RuntimeError(
                f"Run '{run_id}' exceeded persisted model call limit "
                f"({used_models}/{self.max_model_calls})."
            )
        return None

    def after_model(self, state: _RunBudgetState, runtime: Any) -> dict[str, Any] | None:
        """Persist incremented model and requested tool call counts (incl. framework tools)."""
        run_id = self._run_id(runtime)
        if not run_id:
            return None
        messages = state.get("messages", [])
        last_tool_calls = 0
        if messages and isinstance(messages[-1], AIMessage):
            last_tool_calls = len(messages[-1].tool_calls or ())
        prev_models = (
            int(state.get("run_model_calls_used", 0)) if state.get("active_run_id") == run_id else 0
        )
        prev_tools = (
            int(state.get("run_tool_calls_used", 0)) if state.get("active_run_id") == run_id else 0
        )
        next_tools = prev_tools + last_tool_calls
        if last_tool_calls > 0 and next_tools > self.max_tool_calls:
            raise RuntimeError(
                f"Run '{run_id}' exceeded persisted tool call limit "
                f"({next_tools}/{self.max_tool_calls})."
            )
        return {
            "active_run_id": run_id,
            "run_model_calls_used": prev_models + 1,
            "run_tool_calls_used": next_tools,
        }

    async def abefore_model(self, state: _RunBudgetState, runtime: Any) -> dict[str, Any] | None:
        """Async delegation to ``before_model``."""
        return self.before_model(state, runtime)

    async def aafter_model(self, state: _RunBudgetState, runtime: Any) -> dict[str, Any] | None:
        """Async delegation to ``after_model``."""
        return self.after_model(state, runtime)


def build_core_middleware(
    limits: AgentLimitsConfig,
    *,
    mode: AgentMode = "ask",
    model: BaseChatModel | None = None,
    filesystem_backend: BackendProtocol | None = None,
    skill_sources: Sequence[str] = (),
    subagents: Sequence[SubAgent] = (),
    model_thread_limit: int | None = None,
    tool_thread_limit: int | None = None,
) -> Sequence[Any]:
    """Compose supported retry, limit, todo, compaction, fs, skills, and subagent middleware.

    - ``TodoListMiddleware`` (``write_todos``) is enabled only in ``plan``/``build``.
    - ``UnsupportedContentMiddleware`` is always placed last.
    """
    items: list[Any] = [
        ModelRetryMiddleware(max_retries=2, on_failure="error"),
        PersistentRunBudgetMiddleware(
            max_model_calls=limits.max_model_calls,
            max_tool_calls=limits.max_tool_calls,
        ),
        ModelCallLimitMiddleware(
            run_limit=limits.max_model_calls,
            thread_limit=model_thread_limit,
            exit_behavior="error",
        ),
        ToolCallLimitMiddleware(
            run_limit=limits.max_tool_calls,
            thread_limit=tool_thread_limit,
            exit_behavior="continue",
        ),
    ]
    if mode in {"plan", "build"}:
        items.append(TodoListMiddleware())
    if model is not None:
        items.append(
            SummarizationMiddleware(
                model=model,
                trigger=("tokens", limits.context_token_limit),
            )
        )
    if filesystem_backend is not None:
        items.append(
            FilesystemMiddleware(
                backend=filesystem_backend,
                tools=READ_ONLY_FILESYSTEM_TOOLS,
            )
        )
        if skill_sources:
            items.append(
                SkillsMiddleware(
                    backend=filesystem_backend,
                    sources=list(skill_sources),
                )
            )
        if subagents:
            items.append(
                SubAgentMiddleware(
                    backend=filesystem_backend,
                    subagents=list(subagents),
                )
            )
        items.append(UnsupportedContentMiddleware())
    return tuple(items)
