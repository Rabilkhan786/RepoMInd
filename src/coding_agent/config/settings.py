"""Configuration loading, precedence enforcement, and workspace resolution.

Precedence (lowest to highest) for non-security settings:
1. Built-in Pydantic defaults
2. User TOML (``~/.coding-agent/config.toml``)
3. Project TOML (``<workspace>/.coding-agent/config.toml``)
4. Explicit CLI overrides

Security rule: project configuration and CLI overrides can never weaken
trusted global permission or command-trust settings.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from coding_agent.config.schema import AppConfig, PolicyAction, SecretSettings

_POLICY_STRICTNESS: dict[PolicyAction, int] = {
    "allow": 0,
    "ask": 1,
    "deny": 2,
}


class ConfigError(ValueError):
    """Raised when configuration files, overrides, or workspace paths are invalid."""


def resolve_workspace_root(workspace: Path | None = None) -> Path:
    """Resolve and validate the canonical workspace directory without changing cwd.

    Parameters
    ----------
    workspace:
        Optional explicit workspace path. Uses the current directory when omitted.

    Returns
    -------
    Path
        Canonical absolute path to the existing workspace directory.

    Raises
    ------
    ConfigError
        If the path does not exist or is not a directory.
    """
    target = (workspace or Path.cwd()).expanduser()
    try:
        resolved = target.resolve(strict=True)
    except OSError as exc:
        raise ConfigError(f"Workspace path does not exist or cannot be resolved: {target}") from exc

    if not resolved.is_dir():
        raise ConfigError(f"Workspace path is not a directory: {resolved}")
    return resolved


def _read_toml(path: Path) -> dict[str, Any]:
    """Read and parse a TOML file safely using the standard library."""
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file {path}: {exc}") from exc
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries without mutating inputs."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _require_bool(section: str, key: str, value: Any) -> bool:
    """Reject coerced non-boolean security flags such as 'true' or 1."""
    if not isinstance(value, bool):
        raise ConfigError(f"Project config {section}.{key} must be a strict boolean.")
    return value


def _require_int_cap(section: str, key: str, value: Any, max_allowed: int) -> None:
    """Prevent project TOML from inflating trusted global cost/time limits."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Project config {section}.{key} must be a strict integer.")
    if value > max_allowed:
        raise ConfigError(
            f"Project config cannot raise {section}.{key} from {max_allowed} to {value}."
        )


def _reject_security_weakening(global_cfg: AppConfig, project_data: dict[str, Any]) -> None:
    """Ensure project TOML cannot weaken trusted global security policy."""
    project_perms = project_data.get("permissions")
    if isinstance(project_perms, dict):
        for flag in ("allow_outside_workspace", "allow_trusted_host_commands"):
            if flag in project_perms:
                proposed_bool = _require_bool("permissions", flag, project_perms[flag])
                if proposed_bool and not getattr(global_cfg.permissions, flag):
                    raise ConfigError(f"Project config cannot enable {flag}.")

        for field in ("edit_policy", "command_policy"):
            if field in project_perms:
                raw_val = project_perms[field]
                proposed = raw_val.strip().lower() if isinstance(raw_val, str) else raw_val
                current = getattr(global_cfg.permissions, field)
                if proposed not in _POLICY_STRICTNESS:
                    raise ConfigError(
                        f"Project config permissions.{field} has invalid policy '{raw_val}'."
                    )
                if _POLICY_STRICTNESS[proposed] < _POLICY_STRICTNESS[current]:
                    raise ConfigError(
                        f"Project config cannot weaken permissions.{field} "
                        f"from '{current}' to '{proposed}'."
                    )

        if "deny_globs" in project_perms:
            raw_globs = project_perms["deny_globs"]
            if not isinstance(raw_globs, (list, tuple)):
                raise ConfigError("Project config permissions.deny_globs must be a list.")
            proposed_globs = {str(g).replace("\\", "/").strip().lower() for g in raw_globs}
            global_globs = {
                g.replace("\\", "/").strip().lower() for g in global_cfg.permissions.deny_globs
            }
            if global_globs - proposed_globs:
                raise ConfigError(
                    "Project config cannot remove global permissions.deny_globs entries."
                )
        if "allowed_executables" in project_perms:
            raw_exes = project_perms["allowed_executables"]
            if not isinstance(raw_exes, (list, tuple)):
                raise ConfigError("Project config permissions.allowed_executables must be a list.")

            def _norm_exe(val: object) -> str:
                s = str(val).strip().lower()
                return s[:-4] if s.endswith(".exe") else s

            proposed_exes = {_norm_exe(e) for e in raw_exes}
            global_exes = {_norm_exe(e) for e in global_cfg.permissions.allowed_executables}
            if proposed_exes - global_exes:
                raise ConfigError(
                    "Project config cannot expand global permissions.allowed_executables."
                )
        if "docker_image" in project_perms:
            proposed_img = str(project_perms["docker_image"]).strip()
            if proposed_img != global_cfg.permissions.docker_image:
                raise ConfigError("Project config cannot override global permissions.docker_image.")

    project_workspace = project_data.get("workspace")
    if isinstance(project_workspace, dict) and "ignored_dirs" in project_workspace:
        raw_ignored = project_workspace["ignored_dirs"]
        if not isinstance(raw_ignored, (list, tuple)):
            raise ConfigError("Project config workspace.ignored_dirs must be a list.")
        proposed_ignored = {str(d).replace("\\", "/").strip().lower() for d in raw_ignored}
        global_ignored = {
            d.replace("\\", "/").strip().lower() for d in global_cfg.workspace.ignored_dirs
        }
        if global_ignored - proposed_ignored:
            raise ConfigError("Project config cannot remove global workspace.ignored_dirs entries.")

    project_agent = project_data.get("agent")
    if isinstance(project_agent, dict):
        if "max_model_calls" in project_agent:
            _require_int_cap(
                "agent",
                "max_model_calls",
                project_agent["max_model_calls"],
                global_cfg.agent.max_model_calls,
            )
        if "max_tool_calls" in project_agent:
            _require_int_cap(
                "agent",
                "max_tool_calls",
                project_agent["max_tool_calls"],
                global_cfg.agent.max_tool_calls,
            )

    project_model = project_data.get("model")
    if isinstance(project_model, dict) and "timeout_seconds" in project_model:
        _require_int_cap(
            "model",
            "timeout_seconds",
            project_model["timeout_seconds"],
            global_cfg.model.timeout_seconds,
        )

    project_commands = project_data.get("commands")
    if isinstance(project_commands, dict):
        if "trust_project_commands" in project_commands:
            proposed_trust = _require_bool(
                "commands", "trust_project_commands", project_commands["trust_project_commands"]
            )
            if proposed_trust and not global_cfg.commands.trust_project_commands:
                raise ConfigError("Project config cannot enable commands.trust_project_commands.")
        if "global_dir" in project_commands:
            raise ConfigError("Project config cannot override commands.global_dir.")

    if "storage" in project_data:
        raise ConfigError("Project config cannot redirect storage.data_dir.")


def _validate(data: dict[str, Any], source: str) -> AppConfig:
    """Validate merged dictionary into an AppConfig with actionable errors."""
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration from {source}: {exc}") from exc


def load_config(
    *,
    workspace: Path | None = None,
    global_config_path: Path | None = None,
    cli_model: str | None = None,
    cli_mode: str | None = None,
) -> AppConfig:
    """Load and validate configuration with strict precedence and security rules.

    Parameters
    ----------
    workspace:
        Optional workspace directory. Resolved to its canonical path.
    global_config_path:
        Optional override for user TOML location (used in isolated tests).
        Defaults to ``~/.coding-agent/config.toml``.
    cli_model:
        Optional CLI model override (supports ``provider:model`` or ``model``).
    cli_mode:
        Optional CLI mode override (``ask``, ``plan``, or ``build``).

    Returns
    -------
    AppConfig
        Validated non-secret configuration object.
    """
    canonical_root = resolve_workspace_root(workspace)
    user_path = global_config_path or (Path.home() / ".coding-agent" / "config.toml")
    project_path = canonical_root / ".coding-agent" / "config.toml"

    merged: dict[str, Any] = {}
    if user_path.exists():
        merged = _deep_merge(merged, _read_toml(user_path))

    # Validate global policy first so project config is checked against it.
    global_cfg = _validate(merged, str(user_path) if user_path.exists() else "defaults")

    if project_path.exists():
        project_data = _read_toml(project_path)
        _reject_security_weakening(global_cfg, project_data)
        merged = _deep_merge(merged, project_data)

    # Apply explicit CLI overrides for non-security settings only.
    cli_override: dict[str, Any] = {"workspace": {"root": canonical_root}}
    if cli_model is not None:
        if ":" in cli_model:
            provider, model_name = cli_model.split(":", 1)
            cli_override["model"] = {"provider": provider.strip(), "model": model_name.strip()}
        else:
            cli_override["model"] = {"model": cli_model.strip()}
    if cli_mode is not None:
        cli_override["agent"] = {"mode": cli_mode.strip().lower()}

    merged = _deep_merge(merged, cli_override)
    return _validate(merged, "merged configuration")


def load_secrets() -> SecretSettings:
    """Load API credentials from environment variables only."""
    return SecretSettings()


def public_config_dump(config: AppConfig) -> dict[str, Any]:
    """Return a JSON-safe dictionary of non-secret configuration settings."""
    return config.model_dump(mode="json")
