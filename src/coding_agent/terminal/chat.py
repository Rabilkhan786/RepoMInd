"""Rich terminal rendering helpers for status, tools, todos, diffs, and recovery."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table


def render_status_panel(
    console: Console,
    *,
    workspace_root: Path,
    session_id: str,
    model_id: str,
    mode: str,
    active_command: str | None = None,
) -> None:
    """Display workspace, session, model, mode, and optional slash-command tag."""
    lines = [
        f"[bold]Workspace:[/bold] {escape(str(workspace_root))}",
        f"[bold]Session:[/bold] {escape(session_id)}",
        f"[bold]Model:[/bold] {escape(model_id)}",
        f"[bold]Mode:[/bold] {escape(mode)}",
    ]
    if active_command:
        lines.append(f"[bold]Command:[/bold] {escape(active_command)}")
    console.print(Panel("\n".join(lines), title="AI Coding Agent", border_style="cyan"))


def render_tool_event(
    console: Console,
    *,
    tool_name: str,
    status: str,
    summary: str = "",
) -> None:
    """Render one concise tool execution event without exposing secrets."""
    tail = f" — {escape(summary)}" if summary else ""
    console.print(f"[dim]• {escape(tool_name)} [{escape(status)}]{tail}[/dim]")


def render_todos(console: Console, todos: Sequence[dict[str, Any]]) -> None:
    """Render ``write_todos`` progress as a compact Rich table."""
    if not todos:
        console.print("[dim]No tracked tasks.[/dim]")
        return
    table = Table(title="Tasks")
    table.add_column("Status", style="cyan", no_wrap=True)
    table.add_column("Task")
    for item in todos:
        table.add_row(
            escape(str(item.get("status", "pending"))), escape(str(item.get("content", "")))
        )
    console.print(table)


def render_diff(console: Console, diff_text: str, *, title: str = "Diff") -> None:
    """Render a syntax-highlighted unified diff in the terminal."""
    if not diff_text.strip():
        console.print("[dim]No file differences.[/dim]")
        return
    syntax = Syntax(diff_text, "diff", theme="ansi_dark", line_numbers=False)
    console.print(Panel(syntax, title=escape(title), border_style="green"))


def render_recovery_report(
    console: Console,
    *,
    active_run_id: str | None,
    active_status: str | None,
    uncertain_tool_ids: Sequence[str],
    pending_file_history_ids: Sequence[str],
) -> None:
    """Render honest restart reconciliation status for a workspace."""
    if active_run_id is None and not uncertain_tool_ids and not pending_file_history_ids:
        console.print("[green]Workspace clean — no interrupted runs or pending operations.[/green]")
        return
    lines = [
        f"[bold]Active/unresolved run:[/bold] {escape(active_run_id or 'none')} "
        f"({escape(active_status or 'n/a')})",
        f"[bold]Uncertain tool receipts:[/bold] {len(uncertain_tool_ids)}",
        f"[bold]Pending file-history records:[/bold] {len(pending_file_history_ids)}",
    ]
    console.print(Panel("\n".join(lines), title="Restart Recovery Report", border_style="yellow"))
