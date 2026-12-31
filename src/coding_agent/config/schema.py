"""Validated Pydantic configuration schema for the AI Coding Agent.

Keeps public application settings strictly separate from environment-based
credentials so API keys are never written into config dumps, logs, or
session records.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

AgentMode = Literal["ask", "plan", "build"]
PolicyAction = Literal["allow", "ask", "deny"]

DEFAULT_ALLOWED_EXECUTABLES: tuple[str, ...] = (
    "pytest",
    "ruff",
    "mypy",
    "python",
    "python3",
    "uv",
    "git",
)
DEFAULT_DOCKER_IMAGE = "python:3.12-alpine"

DEFAULT_DENY_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    "**/*.pem",
    "**/*.key",
    "**/id_rsa*",
    "**/.git/config",
)


class ModelConfig(BaseModel):
    """Non-secret model provider selection and inference limits."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="openai", min_length=1)
    model: str = Field(default="gpt-4o-mini", min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: int = Field(default=60, ge=5, le=600)


class AgentLimitsConfig(BaseModel):
    """Execution bounds protecting time, cost, and tool retries."""

    model_config = ConfigDict(extra="forbid")

    mode: AgentMode = "ask"
    max_model_calls: int = Field(default=25, ge=1, le=200)
    max_tool_calls: int = Field(default=50, ge=1, le=500)
    context_token_limit: int = Field(default=100_000, ge=4_000, le=2_000_000)


class WorkspaceConfig(BaseModel):
    """Workspace path and bounded file-reading settings."""

    model_config = ConfigDict(extra="forbid")

    root: Path | None = None
    max_read_bytes: int = Field(default=200_000, ge=1_024, le=5_000_000)
    ignored_dirs: tuple[str, ...] = (".git", ".venv", "__pycache__", "node_modules")


class StorageConfig(BaseModel):
    """Paths for local application and LangGraph checkpoint SQLite files."""

    model_config = ConfigDict(extra="forbid")

    data_dir: Path = Field(default_factory=lambda: Path.home() / ".coding-agent" / "data")

    @property
    def application_db_path(self) -> Path:
        """Return the path to the application-owned SQLite database."""
        return self.data_dir / "application.sqlite3"

    @property
    def checkpoints_db_path(self) -> Path:
        """Return the path to the LangGraph checkpointer SQLite database."""
        return self.data_dir / "checkpoints.sqlite3"


class PermissionsConfig(BaseModel):
    """Trusted default permission policy enforced outside model prompts."""

    model_config = ConfigDict(extra="forbid")

    edit_policy: PolicyAction = "ask"
    command_policy: PolicyAction = "ask"
    allow_outside_workspace: bool = False
    allow_trusted_host_commands: bool = False
    deny_globs: tuple[str, ...] = DEFAULT_DENY_GLOBS
    allowed_executables: tuple[str, ...] = DEFAULT_ALLOWED_EXECUTABLES
    docker_image: str = DEFAULT_DOCKER_IMAGE


class CommandsConfig(BaseModel):
    """Locations and trust flag for Markdown slash-command prompts."""

    model_config = ConfigDict(extra="forbid")

    global_dir: Path = Field(default_factory=lambda: Path.home() / ".coding-agent" / "commands")
    trust_project_commands: bool = False


class McpConfig(BaseModel):
    """Explicitly approved external MCP server connections and tool allowlists."""

    model_config = ConfigDict(extra="forbid")

    servers: dict[str, dict[str, object]] = Field(default_factory=dict)
    approved_tools: dict[str, list[str]] = Field(default_factory=dict)


class AppConfig(BaseModel):
    """Root validated non-secret configuration for one application run."""

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentLimitsConfig = Field(default_factory=AgentLimitsConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    permissions: PermissionsConfig = Field(default_factory=PermissionsConfig)
    commands: CommandsConfig = Field(default_factory=CommandsConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)


class SecretSettings(BaseSettings):
    """Environment-only credentials kept separate from public AppConfig."""

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    ollama_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    sourcegraph_token: SecretStr | None = None

    def available_providers(self) -> list[str]:
        """Return names of configured providers without revealing key values."""
        checks = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "gemini": self.google_api_key or self.gemini_api_key,
            "groq": self.groq_api_key,
            "openrouter": self.openrouter_api_key,
            "ollama-cloud": self.ollama_api_key,
        }
        return [name for name, secret in checks.items() if secret is not None]
