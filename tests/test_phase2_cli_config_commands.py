"""Focused Phase 2 tests for CLI, configuration, app lifecycle, and commands."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from coding_agent.app import Application
from coding_agent.cli import app as cli_app
from coding_agent.config import (
    ConfigError,
    load_config,
    load_secrets,
    public_config_dump,
    resolve_workspace_root,
)
from coding_agent.slash_commands import CommandError, load_commands, resolve_slash_command

runner = CliRunner()


def test_resolve_workspace_root_and_invalid_paths(tmp_path: Path) -> None:
    """Validate canonical workspace resolution without changing cwd."""
    original_cwd = Path.cwd()
    workspace = tmp_path / "repo"
    workspace.mkdir()
    assert resolve_workspace_root(workspace) == workspace.resolve()
    assert Path.cwd() == original_cwd

    with pytest.raises(ConfigError, match="does not exist"):
        resolve_workspace_root(tmp_path / "missing")

    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a directory"):
        resolve_workspace_root(file_path)


def test_config_precedence_defaults_global_project_cli(tmp_path: Path) -> None:
    """Verify defaults < user TOML < project TOML < explicit CLI overrides."""
    workspace = tmp_path / "repo"
    (workspace / ".coding-agent").mkdir(parents=True)
    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(
        '[model]\nprovider = "anthropic"\nmodel = "claude-test"\ntemperature = 0.2\n'
        '[agent]\nmode = "plan"\nmax_model_calls = 15\n',
        encoding="utf-8",
    )
    (workspace / ".coding-agent" / "config.toml").write_text(
        '[model]\nmodel = "claude-project"\n[agent]\nmax_model_calls = 10\n',
        encoding="utf-8",
    )

    cfg = load_config(
        workspace=workspace,
        global_config_path=global_cfg,
        cli_model="openai:gpt-override",
        cli_mode="build",
    )
    assert cfg.model.provider == "openai"
    assert cfg.model.model == "gpt-override"
    assert cfg.model.temperature == 0.2
    assert cfg.agent.mode == "build"
    assert cfg.agent.max_model_calls == 10
    assert cfg.workspace.root == workspace.resolve()


@pytest.mark.parametrize(
    ("project_toml", "expected_msg"),
    [
        ("[permissions]\nallow_outside_workspace = true\n", "allow_outside_workspace"),
        ('[permissions]\nallow_outside_workspace = "true"\n', "strict boolean"),
        ("[permissions]\nallow_trusted_host_commands = 1\n", "strict boolean"),
        ('[commands]\ntrust_project_commands = "true"\n', "strict boolean"),
        ("[permissions]\nallow_trusted_host_commands = true\n", "allow_trusted_host_commands"),
        ('[permissions]\nedit_policy = "allow"\n', "cannot weaken permissions.edit_policy"),
        ('[permissions]\ncommand_policy = "allow"\n', "cannot weaken permissions.command_policy"),
        ("[permissions]\ndeny_globs = []\n", "deny_globs"),
        ("[commands]\ntrust_project_commands = true\n", "trust_project_commands"),
        ('[commands]\nglobal_dir = "C:/other"\n', "global_dir"),
        ('[storage]\ndata_dir = "C:/other"\n', "storage.data_dir"),
    ],
)
def test_project_config_cannot_weaken_security(
    tmp_path: Path,
    project_toml: str,
    expected_msg: str,
) -> None:
    """Reject any project TOML attempt to weaken trusted security settings."""
    workspace = tmp_path / "repo"
    (workspace / ".coding-agent").mkdir(parents=True)
    global_cfg = tmp_path / "global.toml"
    (workspace / ".coding-agent" / "config.toml").write_text(project_toml, encoding="utf-8")

    with pytest.raises(ConfigError, match=expected_msg):
        load_config(workspace=workspace, global_config_path=global_cfg)


def test_invalid_toml_and_unknown_keys_fail_cleanly(tmp_path: Path) -> None:
    """Raise actionable ConfigError on syntax errors or extra unknown fields."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[model\nbroken", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid TOML"):
        load_config(workspace=workspace, global_config_path=bad_toml)

    unknown_key = tmp_path / "unknown.toml"
    unknown_key.write_text('[model]\nnot_a_real_field = "x"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        load_config(workspace=workspace, global_config_path=unknown_key)


def test_secrets_never_appear_in_public_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure API keys stay out of public config dumps."""
    sentinel = "sk-synthetic-secret-value-12345"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    workspace = tmp_path / "repo"
    workspace.mkdir()

    cfg = load_config(workspace=workspace, global_config_path=tmp_path / "none.toml")
    secrets = load_secrets()
    assert "openai" in secrets.available_providers()
    serialized = json.dumps(public_config_dump(cfg))
    assert sentinel not in serialized


def test_markdown_commands_discovery_precedence_and_trust(tmp_path: Path) -> None:
    """Load global/project Markdown commands with approved project precedence."""
    global_dir = tmp_path / "global_cmds"
    global_dir.mkdir()
    workspace = tmp_path / "repo"
    project_dir = workspace / ".coding-agent" / "commands"
    project_dir.mkdir(parents=True)

    for name in ("review", "debug", "test", "refactor", "document"):
        (global_dir / f"{name}.md").write_text(f"Global prompt for {name}.", encoding="utf-8")

    (project_dir / "review.md").write_text("Project override for review.", encoding="utf-8")

    # Unapproved project source must NOT override global commands.
    untrusted = load_commands(
        global_dir=global_dir,
        workspace_root=workspace,
        trust_project_commands=False,
    )
    assert set(untrusted) == {"review", "debug", "test", "refactor", "document"}
    assert untrusted["review"].source == "global"
    assert untrusted["review"].prompt == "Global prompt for review."

    # Approved project source overrides matching global command name.
    trusted = load_commands(
        global_dir=global_dir,
        workspace_root=workspace,
        trust_project_commands=True,
    )
    assert trusted["review"].source == "project"
    assert trusted["review"].prompt == "Project override for review."
    assert trusted["debug"].source == "global"

    cmd, args = resolve_slash_command("/review src/app.py", trusted)
    assert cmd.name == "review"
    assert args == "src/app.py"


def test_markdown_commands_reject_bad_names_reserved_unknown_and_traversal(tmp_path: Path) -> None:
    """Reject unknown, reserved, invalid, empty, and escaping command inputs."""
    global_dir = tmp_path / "cmds"
    global_dir.mkdir()
    workspace = tmp_path / "repo"
    workspace.mkdir()

    (global_dir / "review.md").write_text("Review code carefully.", encoding="utf-8")
    loaded = load_commands(global_dir=global_dir, workspace_root=workspace)

    with pytest.raises(CommandError, match="Unknown slash command"):
        resolve_slash_command("/does-not-exist", loaded)

    with pytest.raises(CommandError, match="reserved"):
        resolve_slash_command("/help", loaded)

    with pytest.raises(CommandError, match="Invalid slash command"):
        resolve_slash_command("/../secret", loaded)

    bad_name_dir = tmp_path / "bad_name"
    bad_name_dir.mkdir()
    (bad_name_dir / "bad name!.md").write_text("Nope.", encoding="utf-8")
    with pytest.raises(CommandError, match="Invalid command filename"):
        load_commands(global_dir=bad_name_dir, workspace_root=workspace)

    reserved_dir = tmp_path / "reserved_name"
    reserved_dir.mkdir()
    (reserved_dir / "exit.md").write_text("Nope.", encoding="utf-8")
    with pytest.raises(CommandError, match="conflicts with a reserved command"):
        load_commands(global_dir=reserved_dir, workspace_root=workspace)

    empty_dir = tmp_path / "empty_cmd"
    empty_dir.mkdir()
    (empty_dir / "blank.md").write_text("   \n", encoding="utf-8")
    with pytest.raises(CommandError, match="is empty"):
        load_commands(global_dir=empty_dir, workspace_root=workspace)

    # Symlink escape check (skip only if OS denies unprivileged symlinks).
    escape_dir = tmp_path / "escape_cmds"
    escape_dir.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("Outside content.", encoding="utf-8")
    link = escape_dir / "escape.md"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this test environment.")

    with pytest.raises(CommandError, match="escapes its approved directory"):
        load_commands(global_dir=escape_dir, workspace_root=workspace)


def test_application_lifecycle_closes_cleanly(tmp_path: Path) -> None:
    """Confirm Application initializes cleanly and marks itself closed on exit."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    with Application.create(workspace=workspace, global_config_path=tmp_path / "none.toml") as app:
        assert app.workspace_root == workspace.resolve()
        assert app.closed is False
    assert app.closed is True


def test_cli_help_sessions_and_startup_error(tmp_path: Path) -> None:
    """Verify Typer --help, sessions command, and invalid workspace error."""
    help_result = runner.invoke(cli_app, ["--help"])
    assert help_result.exit_code == 0
    assert "--workspace" in help_result.output
    assert "--model" in help_result.output
    assert "--mode" in help_result.output
    assert "--resume" in help_result.output

    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    sessions_result = runner.invoke(cli_app, ["sessions", "--workspace", str(empty_ws)])
    assert sessions_result.exit_code == 0
    assert "saved sessions" in sessions_result.output.lower()

    bad_ws_result = runner.invoke(cli_app, ["--workspace", str(tmp_path / "missing")])
    assert bad_ws_result.exit_code == 1
    assert "Startup error" in bad_ws_result.output


@pytest.mark.parametrize(
    ("project_toml", "expected_msg"),
    [
        ("[workspace]\nignored_dirs = []\n", "ignored_dirs"),
        ('[workspace]\nignored_dirs = [".venv"]\n', "ignored_dirs"),
        ("[agent]\nmax_model_calls = 200\n", "max_model_calls"),
        ("[agent]\nmax_tool_calls = 500\n", "max_tool_calls"),
        ("[model]\ntimeout_seconds = 600\n", "timeout_seconds"),
    ],
)
def test_sec05_project_config_cannot_remove_ignored_dirs_or_raise_limits(
    tmp_path: Path,
    project_toml: str,
    expected_msg: str,
) -> None:
    """SEC-05: Reject project config removing ignored_dirs or inflating cost/time limits."""
    workspace = tmp_path / "repo"
    (workspace / ".coding-agent").mkdir(parents=True)
    global_cfg = tmp_path / "global.toml"
    (workspace / ".coding-agent" / "config.toml").write_text(project_toml, encoding="utf-8")

    with pytest.raises(ConfigError, match=expected_msg):
        load_config(workspace=workspace, global_config_path=global_cfg)
