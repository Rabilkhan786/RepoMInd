"""Built-in LangChain and Deep Agents middleware composition."""

from __future__ import annotations

import hashlib
import json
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
from langchain_core.messages import AIMessage, ToolMessage

from coding_agent.config.schema import AgentLimitsConfig, AgentMode

READ_ONLY_FILESYSTEM_TOOLS: list[Any] = ["ls", "glob", "grep", "read_file"]


_MUTATION_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "apply_patch"})
_BLOCKED_PREFIXES: tuple[str, ...] = ("ERROR:", "DENIED:", "REJECTED", "UNAVAILABLE:", "BLOCKED:")
DEFAULT_MAX_NO_PROGRESS_STEPS = 4
_RECENT_SIGNATURE_WINDOW = 8


def _trailing_batch_has_mutation(messages: Sequence[Any]) -> bool:
    """Return True when the trailing tool batch contains a real file mutation."""
    last_ai_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], AIMessage):
            last_ai_idx = idx
            break
    if last_ai_idx == -1:
        return False
    return any(
        isinstance(tm, ToolMessage)
        and (tm.name or "") in _MUTATION_TOOLS
        and not str(tm.content).startswith(_BLOCKED_PREFIXES)
        and not str(tm.content).startswith("No changes needed")
        for tm in messages[last_ai_idx + 1 :]
    )


def compute_turn_progress(
    messages: Sequence[Any],
    last_signature: str = "",
    recent_signatures: Sequence[str] = (),
) -> tuple[bool, str]:
    """Assess whether the trailing tool-result batch made meaningful progress.

    Returns ``(made_progress, batch_signature)``. Successful file edits always
    count as progress. Repeated identical tool-result batches, todo-only
    updates, or batches containing only denied/rejected/blocked results do not.
    """
    last_ai_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], AIMessage):
            last_ai_idx = idx
            break
    if last_ai_idx == -1:
        return True, last_signature
    ai_msg = messages[last_ai_idx]
    tool_msgs = [m for m in messages[last_ai_idx + 1 :] if isinstance(m, ToolMessage)]
    if not tool_msgs:
        return True, last_signature

    args_by_id: dict[str, str] = {}
    for tc in getattr(ai_msg, "tool_calls", None) or ():
        if isinstance(tc, dict) and isinstance(tc.get("id"), str):
            args_by_id[tc["id"]] = json.dumps(tc.get("args", {}), sort_keys=True, default=str)

    parts: list[str] = []
    any_file_mutation = False
    all_denied_or_rejected = True
    only_todos = True
    for tm in tool_msgs:
        name = tm.name or "tool"
        content = str(tm.content)
        if name != "write_todos":
            only_todos = False
        if not content.startswith(("DENIED:", "REJECTED", "UNAVAILABLE:", "BLOCKED:")):
            all_denied_or_rejected = False
        if (
            name in _MUTATION_TOOLS
            and not content.startswith(_BLOCKED_PREFIXES)
            and not content.startswith("No changes needed")
        ):
            any_file_mutation = True
        arg_raw = args_by_id.get(tm.tool_call_id or "", "")
        parts.append(f"{name}:{arg_raw}:{content}")

    sig = hashlib.sha256("|".join(sorted(parts)).encode("utf-8", errors="replace")).hexdigest()
    if any_file_mutation:
        return True, sig
    if only_todos or all_denied_or_rejected:
        return False, sig
    if sig == last_signature or sig in recent_signatures:
        return False, sig
    return True, sig


class _RunBudgetState(AgentState[Any]):
    """Checkpointed per-run call counters and progress state scoped by ``run_id``."""

    active_run_id: NotRequired[str]
    run_model_calls_used: NotRequired[int]
    run_tool_calls_used: NotRequired[int]
    no_progress_streak: NotRequired[int]
    last_progress_signature: NotRequired[str]
    recent_progress_signatures: NotRequired[list[str]]


class PersistentRunBudgetMiddleware(AgentMiddleware[_RunBudgetState, Any]):
    """Persist per-run model and tool call budgets in LangGraph checkpointed state.

    Unlike LangChain's ``UntrackedValue`` ``run_limit`` counters, these fields
    survive approval interrupts, clarification pauses, and process restarts.
    Counters reset automatically whenever ``runtime.context.run_id`` changes so
    every independent new run receives a fresh budget.
    """

    state_schema = _RunBudgetState

    def __init__(
        self,
        *,
        max_model_calls: int,
        max_tool_calls: int,
        max_no_progress_steps: int = DEFAULT_MAX_NO_PROGRESS_STEPS,
    ) -> None:
        """Store trusted per-run model, tool, and no-progress ceilings."""
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls
        self.max_no_progress_steps = max_no_progress_steps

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
                "no_progress_streak": 0,
                "last_progress_signature": "",
                "recent_progress_signatures": [],
            }
        used_models = int(state.get("run_model_calls_used", 0))
        if used_models >= self.max_model_calls:
            raise RuntimeError(
                f"Run '{run_id}' exceeded persisted model call limit "
                f"({used_models}/{self.max_model_calls})."
            )
        prev_sig = str(state.get("last_progress_signature", "") or "")
        prev_recent = list(state.get("recent_progress_signatures", ()) or ())
        prev_streak = int(state.get("no_progress_streak", 0))
        made_progress, next_sig = compute_turn_progress(
            state.get("messages", []),
            prev_sig,
            prev_recent,
        )
        if made_progress:
            next_streak = 0
            # Reset window on real file edits so re-running verification counts as fresh progress.
            has_real_edit = _trailing_batch_has_mutation(state.get("messages", []))
            next_recent = (
                [] if has_real_edit else [*prev_recent, next_sig][-_RECENT_SIGNATURE_WINDOW:]
            )
        else:
            next_streak = prev_streak + 1
            next_recent = [*prev_recent, next_sig][-_RECENT_SIGNATURE_WINDOW:]
        if next_streak >= self.max_no_progress_steps:
            raise RuntimeError(
                f"Run '{run_id}' stopped due to no progress "
                f"({next_streak}/{self.max_no_progress_steps} non-progress steps)."
            )
        if next_streak != prev_streak or next_sig != prev_sig or next_recent != prev_recent:
            return {
                "no_progress_streak": next_streak,
                "last_progress_signature": next_sig,
                "recent_progress_signatures": next_recent,
            }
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
        keep_tokens = max(1_000, min(limits.context_token_limit // 4, 12_000))
        items.append(
            SummarizationMiddleware(
                model=model,
                trigger=("tokens", limits.context_token_limit),
                keep=("tokens", keep_tokens),
            )
        )
    if filesystem_backend is not None:
        items.append(
            FilesystemMiddleware(
                backend=filesystem_backend,
                tools=READ_ONLY_FILESYSTEM_TOOLS,
                grep_max_count=100,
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
