"""Core LangChain coder agent, model provider factory, prompts, and middleware."""

from coding_agent.agent.coder import (
    AgentRuntimeContext,
    TurnResult,
    build_coder_agent,
    get_workspace_info,
    run_agent_turn,
)
from coding_agent.agent.middleware import build_core_middleware
from coding_agent.agent.prompts import build_system_prompt
from coding_agent.agent.providers import ProviderError, create_chat_model

__all__ = [
    "AgentRuntimeContext",
    "ProviderError",
    "TurnResult",
    "build_coder_agent",
    "build_core_middleware",
    "build_system_prompt",
    "create_chat_model",
    "get_workspace_info",
    "run_agent_turn",
]
