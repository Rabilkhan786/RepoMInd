"""Single application controller coordinating startup, services, and cleanup."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from coding_agent.config.schema import AppConfig, SecretSettings
from coding_agent.config.settings import load_config, load_secrets
from coding_agent.slash_commands import CommandDefinition, load_commands


@dataclass
class Application:
    """Owns initialized configuration, workspace path, and loaded commands."""

    workspace_root: Path
    config: AppConfig
    secrets: SecretSettings
    commands: dict[str, CommandDefinition] = field(default_factory=dict)
    closed: bool = False

    @classmethod
    def create(
        cls,
        *,
        workspace: Path | None = None,
        global_config_path: Path | None = None,
        cli_model: str | None = None,
        cli_mode: str | None = None,
    ) -> Self:
        """Initialize configuration, workspace validation, and command discovery."""
        config = load_config(
            workspace=workspace,
            global_config_path=global_config_path,
            cli_model=cli_model,
            cli_mode=cli_mode,
        )
        assert config.workspace.root is not None
        workspace_root = config.workspace.root
        secrets = load_secrets()
        commands = load_commands(
            global_dir=config.commands.global_dir,
            workspace_root=workspace_root,
            trust_project_commands=config.commands.trust_project_commands,
        )
        return cls(
            workspace_root=workspace_root,
            config=config,
            secrets=secrets,
            commands=commands,
        )

    def close(self) -> None:
        """Release application resources cleanly (idempotent)."""
        if self.closed:
            return
        self.closed = True

    def __enter__(self) -> Self:
        """Enter managed application lifecycle."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Ensure resources close cleanly on exit or error."""
        self.close()
