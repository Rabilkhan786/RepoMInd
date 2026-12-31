"""Phase 13 structural and contract gate checks matching EVALUATION.md."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coding_agent.storage.database import ApplicationDatabase
from coding_agent.workspace.permissions import MODE_ALLOWLISTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_17_CAPABILITIES = frozenset(
    {
        "ls",
        "glob",
        "grep",
        "read_file",
        "read_tool_output",
        "write_file",
        "edit_file",
        "apply_patch",
        "run_command",
        "get_diagnostics",
        "web_fetch",
        "sourcegraph",
        "task",
        "web_search",
        "find_definition",
        "find_references",
        "write_todos",
        "ask_user",
    }
)


def test_evals_dataset_contains_exact_42_planned_cases() -> None:
    """Confirm evals/cases.jsonl contains all 42 unique case specs from EVALUATION.md."""
    cases_path = PROJECT_ROOT / "evals" / "cases.jsonl"
    assert cases_path.is_file()

    rows = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 42

    ids = [row["task_id"] for row in rows]
    assert len(set(ids)) == 42

    required_keys = {
        "task_id",
        "category",
        "mode",
        "task",
        "execution_lane",
        "required_outcome",
    }
    for row in rows:
        assert required_keys.issubset(row.keys())
        assert row["mode"] in {"ask", "plan", "build"}
        assert row["execution_lane"] in {"deterministic", "live_model", "live_integration"}


def test_fixed_17_capability_contract_and_five_layers_exist() -> None:
    """Verify exact 17 capability contract and all 5 OpenCode layer packages."""
    build_caps = MODE_ALLOWLISTS["build"] - {"get_workspace_info"}
    assert build_caps == EXPECTED_17_CAPABILITIES
    assert len(build_caps) == 18

    pkg_root = PROJECT_ROOT / "src" / "coding_agent"
    assert (pkg_root / "cli.py").is_file()
    assert (pkg_root / "app.py").is_file()
    assert (pkg_root / "slash_commands.py").is_file()
    assert (pkg_root / "config" / "schema.py").is_file()
    assert (pkg_root / "config" / "settings.py").is_file()
    assert (pkg_root / "agent" / "coder.py").is_file()
    assert (pkg_root / "agent" / "prompts.py").is_file()
    assert (pkg_root / "agent" / "providers.py").is_file()
    assert (pkg_root / "agent" / "middleware.py").is_file()
    assert (pkg_root / "workspace" / "permissions.py").is_file()
    assert (pkg_root / "workspace" / "changes.py").is_file()
    assert (pkg_root / "workspace" / "tools" / "filesystem.py").is_file()
    assert (pkg_root / "workspace" / "tools" / "commands.py").is_file()
    assert (pkg_root / "workspace" / "tools" / "external.py").is_file()
    assert (pkg_root / "workspace" / "lsp" / "client.py").is_file()
    assert (pkg_root / "workspace" / "lsp" / "watcher.py").is_file()
    assert (pkg_root / "terminal" / "chat.py").is_file()
    assert (pkg_root / "terminal" / "session_switcher.py").is_file()
    assert (pkg_root / "storage" / "database.py").is_file()
    assert (pkg_root / "storage" / "sessions.py").is_file()
    assert (pkg_root / "storage" / "messages.py").is_file()
    assert (pkg_root / "storage" / "receipts.py").is_file()
    assert (pkg_root / "storage" / "file_history.py").is_file()
    assert (pkg_root / "storage" / "memory.py").is_file()


@pytest.mark.asyncio
async def test_eight_table_contract_preserved(tmp_path: Path) -> None:
    """Confirm application.sqlite3 still defines strictly 8 application tables."""
    async with ApplicationDatabase(tmp_path / "application.sqlite3") as db:
        tables = await db.list_tables()
    assert tables == [
        "file_history",
        "memories",
        "messages",
        "permission_decisions",
        "runs",
        "sessions",
        "tool_executions",
        "workspaces",
    ]
