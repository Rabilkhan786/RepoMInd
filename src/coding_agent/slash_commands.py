"""Minimal approved Markdown slash-command discovery and lookup.

Commands are reusable plain-text prompt files stored as ``<name>.md`` under:
- Global: ``~/.coding-agent/commands/``
- Project: ``<workspace>/.coding-agent/commands/`` (only when approved)

Approved project commands take precedence over global commands with the same
name. Command files are never executed as scripts and cannot grant permissions.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CommandSource = Literal["global", "project"]

COMMAND_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

RESERVED_COMMANDS: frozenset[str] = frozenset(
    {"help", "exit", "quit", "sessions", "mode", "model", "config", "clear"}
)


class CommandError(ValueError):
    """Raised when a Markdown command definition or invocation is invalid."""


@dataclass(frozen=True)
class CommandDefinition:
    """Validated Markdown prompt command loaded from an approved source."""

    name: str
    source: CommandSource
    path: Path
    prompt: str
    sha256: str


def _scan_command_dir(directory: Path, source: CommandSource) -> dict[str, CommandDefinition]:
    """Discover and validate Markdown commands inside one approved directory."""
    if not directory.exists():
        return {}

    try:
        canonical_root = directory.resolve(strict=True)
    except OSError as exc:
        raise CommandError(f"Could not resolve {source} commands directory: {directory}") from exc

    if not canonical_root.is_dir():
        raise CommandError(f"{source.capitalize()} commands path is not a directory: {directory}")

    discovered: dict[str, CommandDefinition] = {}
    for entry in sorted(canonical_root.iterdir()):
        if entry.suffix.lower() != ".md":
            continue

        command_name = entry.stem.lower()
        if not COMMAND_NAME_PATTERN.match(entry.stem):
            raise CommandError(f"Invalid command filename '{entry.name}' in {canonical_root}.")
        if command_name in RESERVED_COMMANDS:
            raise CommandError(
                f"Command '/{command_name}' in {canonical_root} conflicts with a reserved command."
            )

        try:
            resolved_file = entry.resolve(strict=True)
        except OSError as exc:
            raise CommandError(f"Could not resolve command file {entry}: {exc}") from exc

        if not resolved_file.is_relative_to(canonical_root) or not resolved_file.is_file():
            raise CommandError(
                f"Command file '{entry.name}' escapes its approved directory {canonical_root}."
            )

        if command_name in discovered:
            raise CommandError(
                f"Duplicate command '/{command_name}' in {source} directory {canonical_root}."
            )

        raw_bytes = resolved_file.read_bytes()
        try:
            prompt = raw_bytes.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise CommandError(f"Command file {resolved_file} is not valid UTF-8.") from exc

        if not prompt:
            raise CommandError(f"Command file {resolved_file} is empty.")

        digest = hashlib.sha256(raw_bytes).hexdigest()
        discovered[command_name] = CommandDefinition(
            name=command_name,
            source=source,
            path=resolved_file,
            prompt=prompt,
            sha256=digest,
        )

    return discovered


def load_commands(
    *,
    global_dir: Path,
    workspace_root: Path,
    trust_project_commands: bool = False,
) -> dict[str, CommandDefinition]:
    """Load approved global and (optionally) project Markdown slash commands.

    Global commands load first. When ``trust_project_commands`` is True, valid
    project commands override matching global names.
    """
    commands = _scan_command_dir(global_dir, "global")
    if trust_project_commands:
        project_dir = workspace_root / ".coding-agent" / "commands"
        project_commands = _scan_command_dir(project_dir, "project")
        commands.update(project_commands)
    return commands


def resolve_slash_command(
    raw_input: str,
    commands: dict[str, CommandDefinition],
) -> tuple[CommandDefinition, str]:
    """Parse a ``/<name> [args]`` input and return the matched command and arguments.

    Raises
    ------
    CommandError
        If the input is malformed, targets a reserved command, or is unknown.
    """
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        raise CommandError("Slash command input must start with '/'.")

    parts = stripped[1:].split(maxsplit=1)
    if not parts:
        raise CommandError("Empty slash command.")

    name = parts[0].lower()
    args = parts[1].strip() if len(parts) > 1 else ""

    if not COMMAND_NAME_PATTERN.match(parts[0]):
        raise CommandError(f"Invalid slash command name: '/{parts[0]}'.")
    if name in RESERVED_COMMANDS:
        raise CommandError(f"'/{name}' is a reserved CLI command, not a Markdown prompt command.")

    command = commands.get(name)
    if command is None:
        raise CommandError(f"Unknown slash command: '/{name}'.")
    return command, args
