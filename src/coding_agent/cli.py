"""Typer and Rich command-line entry point for the AI Coding Agent."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt

from coding_agent.agent import ProviderError, build_coder_agent, create_chat_model, run_agent_turn
from coding_agent.agent.coder import resume_agent_turn
from coding_agent.app import Application
from coding_agent.config.settings import ConfigError, public_config_dump
from coding_agent.slash_commands import RESERVED_COMMANDS, CommandError, resolve_slash_command
from coding_agent.storage import (
    ApplicationDatabase,
    MessageService,
    RunConflictError,
    SessionService,
    compute_config_hash,
    init_checkpoint_db_path,
)
from coding_agent.storage.file_history import FileHistoryService
from coding_agent.storage.memory import MemoryRepository, extract_and_persist_memories
from coding_agent.storage.receipts import ReceiptService
from coding_agent.terminal.chat import (
    render_diff,
    render_recovery_report,
    render_status_panel,
    render_todos,
    render_tool_event,
)
from coding_agent.terminal.session_switcher import SessionSwitcher, SessionSwitchError
from coding_agent.workspace.changes import FileConflictError, restore_file_change
from coding_agent.workspace.lsp.client import LspClientManager
from coding_agent.workspace.lsp.watcher import WorkspaceWatcher
from coding_agent.workspace.tools.commands import cleanup_session_background_processes
from coding_agent.workspace.tools.external import load_approved_mcp_tools
from coding_agent.workspace.tools.filesystem import GuardedWorkspaceBackend

app = typer.Typer(
    name="coding-agent",
    help="Local terminal-based AI Coding Agent inspired by OpenCode.",
    no_args_is_help=False,
)
console = Console()


def _render_banner(application: Application, session_id: str) -> None:
    """Display workspace, session, model, mode, and command summary without secrets."""
    cfg = application.config
    providers = ", ".join(application.secrets.available_providers()) or "none detected"
    cmds = ", ".join(f"/{name}" for name in sorted(application.commands)) or "none"
    body = (
        f"[bold]Workspace:[/bold] {escape(str(application.workspace_root))}\n"
        f"[bold]Session:[/bold] {escape(session_id)}\n"
        f"[bold]Model:[/bold] {escape(f'{cfg.model.provider}:{cfg.model.model}')}\n"
        f"[bold]Mode:[/bold] {escape(cfg.agent.mode)}\n"
        f"[bold]Configured provider keys:[/bold] {escape(providers)}\n"
        f"[bold]Prompt commands:[/bold] {escape(cmds)}"
    )
    console.print(Panel(body, title="AI Coding Agent", border_style="cyan"))


async def _run_interactive_session(application: Application, resume_id: str | None) -> None:
    """Run one persistent interactive session backed by SQLite and AsyncSqliteSaver."""
    cfg = application.config
    model_id = f"{cfg.model.provider}:{cfg.model.model}"
    app_db_path = cfg.storage.application_db_path
    cp_db_path = init_checkpoint_db_path(cfg.storage.data_dir)

    try:
        model = create_chat_model(cfg.model, application.secrets)
    except ProviderError as exc:
        console.print(f"[bold red]Provider error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    async with ApplicationDatabase(app_db_path) as db:
        sessions = SessionService(db)
        messages = MessageService(db)
        ws = await sessions.get_or_create_workspace(application.workspace_root)

        if resume_id is not None:
            session = await sessions.get_session(resume_id, workspace_id=ws.id)
            if session is None:
                console.print(
                    f"[bold red]Session '{escape(resume_id)}' "
                    "not found in this workspace.[/bold red]"
                )
                raise typer.Exit(code=1)
        else:
            session = await sessions.create_session(
                workspace_id=ws.id,
                title="Interactive session",
                model=model_id,
                mode=cfg.agent.mode,
            )

        receipts = ReceiptService(db)
        history = FileHistoryService(db)
        memory_repo = MemoryRepository(db)
        prior_memories = await memory_repo.retrieve_memories(
            workspace_id=ws.id, include_global=True, limit=15
        )
        memory_lines = [
            f"[{m.scope}/{m.type}] {json.dumps(m.content, ensure_ascii=False)}"
            for m in prior_memories
        ]
        global_skills_dir = Path.home() / ".coding-agent" / "skills"
        project_skills_dir = application.workspace_root / ".coding-agent" / "skills"
        sources_list: list[str] = []
        extra_routes_map: dict[str, object] = {}
        if global_skills_dir.is_dir():
            sources_list.append("/skills/")
            extra_routes_map["/skills/"] = GuardedWorkspaceBackend(
                workspace_root=global_skills_dir,
                deny_globs=cfg.permissions.deny_globs,
                ignored_dirs=cfg.workspace.ignored_dirs,
                read_only=True,
            )
        if cfg.commands.trust_project_commands and project_skills_dir.is_dir():
            sources_list.append("/project-skills/")
            extra_routes_map["/project-skills/"] = GuardedWorkspaceBackend(
                workspace_root=project_skills_dir,
                deny_globs=cfg.permissions.deny_globs,
                ignored_dirs=cfg.workspace.ignored_dirs,
                read_only=True,
            )
        skill_sources: tuple[str, ...] = tuple(sources_list)
        extra_routes: dict[str, object] | None = extra_routes_map or None

        sourcegraph_token = (
            application.secrets.sourcegraph_token.get_secret_value()
            if application.secrets.sourcegraph_token is not None
            else None
        )
        tavily_api_key = (
            application.secrets.tavily_api_key.get_secret_value()
            if application.secrets.tavily_api_key is not None
            else None
        )
        approved_mcp_map = {
            server: frozenset(names) for server, names in cfg.mcp.approved_tools.items()
        }
        mcp_tools = (
            await load_approved_mcp_tools(
                connections=cfg.mcp.servers,
                approved_tools=approved_mcp_map,
            )
            if cfg.mcp.servers and approved_mcp_map
            else []
        )
        switcher = SessionSwitcher(db)
        lsp_manager = LspClientManager()
        watcher = WorkspaceWatcher(
            workspace_root=application.workspace_root,
            on_changes=lsp_manager.sync_changes,
            ignored_dirs=frozenset(cfg.workspace.ignored_dirs),
        )
        await watcher.start()
        try:
            async with AsyncSqliteSaver.from_conn_string(str(cp_db_path)) as checkpointer:

                def _make_agent() -> object:
                    return build_coder_agent(
                        model=model,
                        mode=cfg.agent.mode,
                        workspace_root=application.workspace_root,
                        limits=cfg.agent,
                        checkpointer=checkpointer,
                        skill_sources=skill_sources,
                        extra_routes=extra_routes,
                        permissions=cfg.permissions,
                        receipts=receipts,
                        history=history,
                        memory_lines=memory_lines,
                        ignored_dirs=cfg.workspace.ignored_dirs,
                        max_read_bytes=cfg.workspace.max_read_bytes,
                        extra_tools=mcp_tools,
                        lsp_client_manager=lsp_manager,
                        sourcegraph_token=sourcegraph_token,
                        tavily_api_key=tavily_api_key,
                        enable_subagents=True,
                    )

                agent = _make_agent()

                def _current_cfg_summary() -> dict[str, object]:
                    return {
                        "max_model_calls": cfg.agent.max_model_calls,
                        "max_tool_calls": cfg.agent.max_tool_calls,
                        "deny_globs": list(cfg.permissions.deny_globs),
                        "ignored_dirs": list(cfg.workspace.ignored_dirs),
                        "command_policy": cfg.permissions.command_policy,
                        "allow_trusted_host_commands": (
                            cfg.permissions.allow_trusted_host_commands
                        ),
                    }

                def _handle_interrupt(payload: dict[str, object]) -> str:
                    if payload.get("type") == "waiting_input":
                        return prompt_clarification(str(payload.get("question", "Clarify:")))
                    args_obj = payload.get("arguments")
                    args_dict = args_obj if isinstance(args_obj, dict) else {}
                    return prompt_approval(
                        str(payload.get("tool", "tool")),
                        args_dict,
                        str(payload.get("arguments_hash", "")),
                    )

                def _handle_tool(name: str, output: str) -> None:
                    status = (
                        "failed"
                        if output.startswith(("ERROR:", "DENIED:", "UNAVAILABLE:"))
                        else "ok"
                    )
                    render_tool_event(console, tool_name=name, status=status)
                    if name in {"write_file", "edit_file", "apply_patch"} and output.startswith(
                        "--- "
                    ):
                        render_diff(console, output, title=name)

                seen_session_ids: set[str] = {session.id}
                _render_banner(application, session.id)
                if resume_id is not None:
                    recovery = await switcher.inspect_recovery(ws.id)
                    if not recovery.is_clean:
                        render_recovery_report(
                            console,
                            active_run_id=recovery.active_run_id,
                            active_status=recovery.active_status,
                            uncertain_tool_ids=recovery.uncertain_tool_ids,
                            pending_file_history_ids=recovery.pending_file_history_ids,
                        )
                        if recovery.active_run_id is not None and recovery.active_status in {
                            "waiting_approval",
                            "waiting_input",
                        }:
                            waiting_run = await sessions.get_run(recovery.active_run_id)
                            expected_cfg_hash = compute_config_hash(
                                {
                                    "model": model_id,
                                    "mode": cfg.agent.mode,
                                    **_current_cfg_summary(),
                                }
                            )
                            if (
                                waiting_run is not None
                                and waiting_run.owner_token is None
                                and waiting_run.session_id == session.id
                            ):
                                choice = Prompt.ask(
                                    "Resume waiting interrupted run?",
                                    choices=["resume", "skip"],
                                    default="skip",
                                )
                                if choice == "resume":
                                    try:
                                        resumed = await resume_agent_turn(
                                            agent=agent,
                                            sessions=sessions,
                                            messages=messages,
                                            run_id=waiting_run.id,
                                            expected_config_hash=expected_cfg_hash,
                                            workspace_id=ws.id,
                                            workspace_root=application.workspace_root,
                                            session_id=session.id,
                                            mode=cfg.agent.mode,
                                            on_tool_event=_handle_tool,
                                            on_text_chunk=lambda text: console.print(
                                                f"[bold green]agent>[/bold green] {escape(text)}"
                                            ),
                                            on_interrupt=_handle_interrupt,
                                            on_todos=lambda items: render_todos(console, items),
                                            limits=cfg.agent,
                                            receipts=receipts,
                                        )
                                        if resumed.error:
                                            console.print(
                                                f"[bold red]Resume failed:[/bold red] "
                                                f"{escape(resumed.error)}"
                                            )
                                    except RunConflictError as exc:
                                        console.print(
                                            f"[bold yellow]Resume blocked:[/bold yellow] "
                                            f"{escape(str(exc))}"
                                        )
                mode_note = (
                    "Build mode: file edits and commands require explicit approval."
                    if cfg.agent.mode == "build"
                    else "Read-only mode: file edits and shell commands are disabled."
                )
                console.print(f"[dim]Type /help for commands or /exit to quit. {mode_note}[/dim]\n")

                while True:
                    try:
                        raw = Prompt.ask("[bold cyan]coding-agent[/bold cyan]").strip()
                    except (EOFError, KeyboardInterrupt):
                        console.print("\n[dim]Exiting cleanly.[/dim]")
                        return

                    if not raw:
                        continue

                    prompt_text: str | None = None
                    if raw.startswith("/"):
                        head = raw[1:].split(maxsplit=1)[0].lower()
                        if head in {"exit", "quit"}:
                            console.print("[dim]Goodbye.[/dim]")
                            return
                        if head == "help":
                            reserved = ", ".join(f"/{name}" for name in sorted(RESERVED_COMMANDS))
                            console.print(f"Reserved commands: {reserved}")
                            if application.commands:
                                for name, cmd in sorted(application.commands.items()):
                                    console.print(f"  /{name} ({cmd.source}) -> {cmd.path.name}")
                            else:
                                console.print("No approved Markdown prompt commands loaded.")
                            continue
                        if head == "config":
                            console.print(json.dumps(public_config_dump(cfg), indent=2))
                            continue
                        if head == "sessions":
                            rows = await sessions.list_sessions(ws.id)
                            for row in rows:
                                marker = " *" if row.id == session.id else ""
                                console.print(
                                    f"{escape(row.id)}{marker}  {escape(row.mode)}  "
                                    f"{escape(row.model)}  ({escape(row.updated_at)})"
                                )
                            continue
                        if head == "mode":
                            parts = raw.split(maxsplit=1)
                            new_mode = parts[1].strip().lower() if len(parts) > 1 else ""
                            if new_mode not in {"ask", "plan", "build"}:
                                console.print("[yellow]Usage: /mode <ask|plan|build>[/yellow]")
                                continue
                            try:
                                await switcher.switch_mode(
                                    workspace_id=ws.id,
                                    session_id=session.id,
                                    new_mode=new_mode,  # type: ignore[arg-type]
                                )
                            except SessionSwitchError as exc:
                                console.print(f"[bold yellow]{escape(str(exc))}[/bold yellow]")
                                continue
                            if new_mode != "build":
                                mode_errors: list[str] = []
                                await cleanup_session_background_processes(
                                    session.id, workspace_id=ws.id, errors=mode_errors
                                )
                                for msg in mode_errors:
                                    console.print(f"[bold yellow]{escape(msg)}[/bold yellow]")
                            cfg.agent.mode = new_mode  # type: ignore[assignment]
                            agent = _make_agent()
                            render_status_panel(
                                console,
                                workspace_root=application.workspace_root,
                                session_id=session.id,
                                model_id=model_id,
                                mode=cfg.agent.mode,
                            )
                            continue
                        if head == "model":
                            parts = raw.split(maxsplit=1)
                            spec = parts[1].strip() if len(parts) > 1 else ""
                            if ":" not in spec:
                                console.print("[yellow]Usage: /model <provider:model>[/yellow]")
                                continue
                            prov, mname = spec.split(":", 1)
                            old_prov, old_mname = cfg.model.provider, cfg.model.model
                            cfg.model.provider, cfg.model.model = prov.strip(), mname.strip()
                            try:
                                new_model = create_chat_model(cfg.model, application.secrets)
                                await switcher.switch_model(
                                    workspace_id=ws.id,
                                    session_id=session.id,
                                    new_model=f"{cfg.model.provider}:{cfg.model.model}",
                                )
                            except (ProviderError, SessionSwitchError) as exc:
                                cfg.model.provider, cfg.model.model = old_prov, old_mname
                                console.print(f"[bold yellow]{escape(str(exc))}[/bold yellow]")
                                continue
                            model = new_model
                            model_id = f"{cfg.model.provider}:{cfg.model.model}"
                            agent = _make_agent()
                            render_status_panel(
                                console,
                                workspace_root=application.workspace_root,
                                session_id=session.id,
                                model_id=model_id,
                                mode=cfg.agent.mode,
                            )
                            continue
                        if head == "clear":
                            try:
                                report = await switcher.inspect_recovery(ws.id)
                                if not report.is_clean:
                                    render_recovery_report(
                                        console,
                                        active_run_id=report.active_run_id,
                                        active_status=report.active_status,
                                        uncertain_tool_ids=report.uncertain_tool_ids,
                                        pending_file_history_ids=report.pending_file_history_ids,
                                    )
                                    continue
                                clear_errors: list[str] = []
                                await cleanup_session_background_processes(
                                    session.id, workspace_id=ws.id, errors=clear_errors
                                )
                                for msg in clear_errors:
                                    console.print(f"[bold yellow]{escape(msg)}[/bold yellow]")
                                session = await sessions.create_session(
                                    workspace_id=ws.id,
                                    title="Interactive session",
                                    model=model_id,
                                    mode=cfg.agent.mode,
                                )
                                seen_session_ids.add(session.id)
                                render_status_panel(
                                    console,
                                    workspace_root=application.workspace_root,
                                    session_id=session.id,
                                    model_id=model_id,
                                    mode=cfg.agent.mode,
                                )
                            except SessionSwitchError as exc:
                                console.print(f"[bold yellow]{escape(str(exc))}[/bold yellow]")
                            continue
                        if head == "rollback":
                            parts = raw.split(maxsplit=1)
                            hist_id = parts[1].strip() if len(parts) > 1 else ""
                            if not hist_id:
                                console.print("[yellow]Usage: /rollback <file_history_id>[/yellow]")
                                continue
                            decision = Prompt.ask(
                                f"Restore file history '{escape(hist_id)}'?",
                                choices=["approve", "reject"],
                                default="reject",
                            )
                            if decision != "approve":
                                console.print("[dim]Rollback cancelled.[/dim]")
                                continue
                            try:
                                rb_run, rb_claim = await sessions.start_run(
                                    session_id=session.id,
                                    workspace_id=ws.id,
                                    model=model_id,
                                    mode=cfg.agent.mode,
                                    config_hash="rollback",
                                )
                                rb_op = await receipts.record_proposal(
                                    run_id=rb_run.id,
                                    tool_call_id=f"rollback-{hist_id}",
                                    tool_name="write_file",
                                    arguments={"rollback_history_id": hist_id},
                                )
                                try:
                                    res = await restore_file_change(
                                        workspace_root=application.workspace_root,
                                        original_history_id=hist_id,
                                        restore_tool_execution_id=rb_op.id,
                                        history=history,
                                        deny_globs=cfg.permissions.deny_globs,
                                        ignored_dirs=cfg.workspace.ignored_dirs,
                                    )
                                    await receipts.transition_tool(
                                        tool_execution_id=rb_op.id, new_status="succeeded"
                                    )
                                    await sessions.transition_run(
                                        claim=rb_claim, new_status="succeeded", release_claim=True
                                    )
                                    render_diff(console, res.diff, title=f"rollback {hist_id}")
                                except (FileConflictError, OSError) as exc:
                                    await receipts.transition_tool(
                                        tool_execution_id=rb_op.id,
                                        new_status="failed",
                                        error=str(exc),
                                    )
                                    await sessions.transition_run(
                                        claim=rb_claim,
                                        new_status="failed",
                                        error=str(exc),
                                        release_claim=True,
                                    )
                                    console.print(f"[bold red]{escape(str(exc))}[/bold red]")
                            except RunConflictError as exc:
                                console.print(f"[bold yellow]{escape(str(exc))}[/bold yellow]")
                            continue
                        if head in RESERVED_COMMANDS:
                            console.print(
                                f"[yellow]/{head} is reserved and handled "
                                "in session controls.[/yellow]"
                            )
                            continue

                        try:
                            cmd, args = resolve_slash_command(raw, application.commands)
                        except CommandError as exc:
                            console.print(f"[red]{escape(str(exc))}[/red]")
                            continue
                        prompt_text = f"{cmd.prompt}\n\n{args}".strip() if args else cmd.prompt

                    try:
                        result = await run_agent_turn(
                            agent=agent,
                            sessions=sessions,
                            messages=messages,
                            workspace_id=ws.id,
                            workspace_root=application.workspace_root,
                            session_id=session.id,
                            model_id=model_id,
                            mode=cfg.agent.mode,
                            display_user_text=raw,
                            prompt_user_text=prompt_text,
                            on_tool_event=_handle_tool,
                            on_text_chunk=lambda text: console.print(
                                f"[bold green]agent>[/bold green] {escape(text)}"
                            ),
                            on_interrupt=_handle_interrupt,
                            on_todos=lambda items: render_todos(console, items),
                            config_summary=_current_cfg_summary(),
                        )
                    except RunConflictError as exc:
                        console.print(
                            f"[bold yellow]Session conflict:[/bold yellow] {escape(str(exc))}"
                        )
                        continue
                    if result.error:
                        console.print(f"[bold red]Run failed:[/bold red] {escape(result.error)}")
                        if cfg.agent.mode == "build":
                            ver_status = result.verification_status or "not_run"
                            console.print(
                                "[bold yellow]Verification status: "
                                f"{escape(ver_status)}[/bold yellow]"
                            )
                    elif result.run.status == "succeeded":
                        if cfg.agent.mode == "build":
                            ver_status = result.verification_status or "not_run"
                            style = (
                                "bold green"
                                if ver_status == "passed"
                                else "bold red"
                                if ver_status == "failed"
                                else "bold yellow"
                            )
                            console.print(
                                f"[{style}]Verification status: {escape(ver_status)}[/{style}]"
                            )
                        if result.assistant_text:
                            try:
                                save_choice = Prompt.ask(
                                    "Save durable memory from this turn?",
                                    choices=["save", "skip"],
                                    default="skip",
                                )
                            except (EOFError, KeyboardInterrupt):
                                console.print("\n[dim]Exiting cleanly.[/dim]")
                                return
                            if save_choice == "save":
                                saved_mems, mem_err = await extract_and_persist_memories(
                                    model=model,
                                    repo=memory_repo,
                                    workspace_id=ws.id,
                                    source_run_id=result.run.id,
                                    messages=[
                                        {"role": "user", "content": raw},
                                        {"role": "assistant", "content": result.assistant_text},
                                    ],
                                )
                                if saved_mems:
                                    console.print(
                                        f"[dim]• remembered {len(saved_mems)} item(s) "
                                        "in local memory[/dim]"
                                    )
                                elif mem_err:
                                    console.print(f"[dim]• {escape(mem_err)}[/dim]")

        finally:
            all_ids = locals().get("seen_session_ids", {session.id}) | {session.id}
            for sid in all_ids:
                exit_errors: list[str] = []
                await cleanup_session_background_processes(
                    sid, workspace_id=ws.id, errors=exit_errors
                )
                for msg in exit_errors:
                    console.print(f"[bold yellow]{escape(msg)}[/bold yellow]")
            await watcher.stop()
            await lsp_manager.aclose()


async def _list_workspace_sessions(application: Application) -> None:
    """Print saved sessions for the active workspace from SQLite."""
    db_path = application.config.storage.application_db_path
    if not db_path.exists():
        console.print("[dim]No saved sessions yet for this workspace.[/dim]")
        return

    async with ApplicationDatabase(db_path) as db:
        sessions = SessionService(db)
        ws = await sessions.get_or_create_workspace(application.workspace_root)
        items = await sessions.list_sessions(ws.id)
        if not items:
            console.print("[dim]No saved sessions yet for this workspace.[/dim]")
            return
        for item in items:
            console.print(
                f"{escape(item.id)}  [bold]{escape(item.mode)}[/bold]  {escape(item.model)}  "
                f"{escape(item.title)} ({escape(item.updated_at)})"
            )


@app.callback(invoke_without_command=True)
def start(
    ctx: typer.Context,
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Path to the target local workspace."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Configured model (e.g. openai:gpt-4o-mini)."),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Agent mode: ask, plan, or build."),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Session ID to resume in this workspace."),
    ] = None,
) -> None:
    """Start the interactive AI Coding Agent CLI in the selected workspace."""
    if ctx.invoked_subcommand is not None:
        return

    try:
        application = Application.create(
            workspace=workspace,
            cli_model=model,
            cli_mode=mode,
        )
    except (ConfigError, CommandError) as exc:
        console.print(f"[bold red]Startup error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    with application:
        asyncio.run(_run_interactive_session(application, resume))


@app.command()
def sessions(
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Path to the target local workspace."),
    ] = None,
) -> None:
    """List saved coding sessions for the selected workspace."""
    try:
        application = Application.create(workspace=workspace)
    except (ConfigError, CommandError) as exc:
        console.print(f"[bold red]Startup error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    with application:
        asyncio.run(_list_workspace_sessions(application))


def main() -> None:
    """Run the Typer CLI application."""
    app()


def prompt_approval(tool_name: str, sanitized_args: dict[str, object], arguments_hash: str) -> str:
    """Ask the developer to approve or reject one exact tool proposal."""
    preview = json.dumps(sanitized_args, indent=2, default=str)
    console.print(
        Panel(
            f"[bold]Tool:[/bold] {escape(tool_name)}\n"
            f"[bold]Args SHA-256:[/bold] {escape(arguments_hash[:16])}\n"
            f"[bold]Arguments:[/bold]\n{escape(preview)}",
            title="Approval Required (waiting_approval)",
            border_style="yellow",
        )
    )
    return Prompt.ask("Decision", choices=["approve", "reject"], default="reject")


def prompt_clarification(question: str) -> str:
    """Collect a clarification answer (never grants tool approval)."""
    console.print(
        Panel(
            escape(question),
            title="Clarification Needed (waiting_input)",
            border_style="cyan",
        )
    )
    return Prompt.ask("Answer")
